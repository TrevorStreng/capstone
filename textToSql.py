import requests
import os
from pathlib import Path
import json
import sqlite3
import argparse
import csv
import random
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg import sql
import re
import time

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("MODEL", "qwen2.5-coder:3b")
SPIDER = Path(os.environ.get("SPIDER_DIR", Path.home() / "capstone/spider_data"))
EMBEDDING_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

EX_NUM = 3

parser = argparse.ArgumentParser(description='text to sql comaprison tool')
# parser.add_argument('--eval', choices=["quick", "official"], default="official")
parser.add_argument('--reembed', action='store_true')
args = parser.parse_args()

SQL_KEYWORDS = {
    "select",
    "where",
    "from",
    "group",
    "by",
    "having",
    "order",
    "limit",
    "intersect",
    "union",
    "except",
    "join",
    "on",
    "as",
    "and",
    "or",
    "not",
    "between",
    "in",
    "like",
    "is",
    "exists",
    "null",
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "distinct",
    "asc",
    "desc",
    "left",
    "inner",
    "outer",
    "case",
    "when",
    "then",
    "and",
    "else",
    "end",
    "cast",
    "=",
    ">",
    "<",
    ">=",
    "<=",
    "!=",
    "<>",
    "+",
    "-",
    "*",
    "/",
    "(",
    ")",
    ",",
}
# EVAL = args.eval

def promptModel(prompt):
    r = requests.post(f"{OLLAMA_URL}/api/generate",
    json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},
        
    })
    r.raise_for_status()
    return r.json()["response"]

def getEmbeddingVectors(questions):
    vectors = []
    for start in range(0, len(questions), 256):
        batch = questions[start:start + 256]
        r = requests.post(f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": batch
        })
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    return np.array(vectors)

def zeroShotPrompt(schema, question):
    return f"""
    Write an SQL query based on the schema that answers the question. Simply provide a string of the sql query without an explanation and no extra words or characters.
    <schema>
    {schema}
    </schema>
    <question>
    {question}
    </question>
    """

def fewShotPrompt(schema, question, examples):
    example_text = ""
    for ex in examples:
        example_text += f"""
        <example>
        <question>{ex['question']}</question>
        <sql>{ex['query']}</sql>
        </example>
        """
    return f"""
    Write an SQL query based on the schema that answers the question. Simply provide a string of the sql query without an explanation and no extra words or characters.

    Here are a few example questions and their SQL queries from another database:
    {example_text}


    <schema>{schema}</schema>
    <question>{question}</question>
    """

def getSchema(con):
    rows = con.execute("SELECT sql FROM sqlite_master WHERE type='table';").fetchall()
    schema = "\n\n".join(r[0].strip() for r in rows)
    return schema

def retrieveExamples(pg, vector, k=EX_NUM, column="q_emb"):
    query = sql.SQL(
        "SELECT question, query FROM train_examples ORDER BY {} <=> %s LIMIT %s"
    ).format(sql.Identifier(column))

    with pg.cursor(row_factory=dict_row) as cur:
        cur.execute(query, (vector, k))
        return cur.fetchall()

def maskQuestion(question, maskedWords):
    question = re.sub(r"(?<!\w)'[^']*'(?!\w)", "<mask>", question)
    question = re.sub(r'"[^"]*"', "<mask>", question)
    question = re.sub(r"\b\d+(\.\d+)?\b", "<mask>", question)
    for name in maskedWords:
        question = re.sub(r"\b" + re.escape(name) + r"s?\b", "<mask>", question, flags=re.IGNORECASE)
    return question

def buildMaskedMap():
    tables = json.load(open(SPIDER / "tables.json"))
    schema_names = {}
    for db in tables:
        names = set()
        for table in db["table_names"]:
            names.add(table.lower())
        for col in db["column_names"] :
            name = col[1]
            if name != "*":
                names.add(name.lower())
        schema_names[db["db_id"]] = sorted(names, key=len, reverse=True)
    return schema_names

def skeletonize(query):
    query = query.lower()
    tokens = re.findall(r"'[^']*'|\"[^\"]*\"|[\w.]+|>=|<=|!=|<>|[^\s\w]", query)
    skeleton = [t if t in SQL_KEYWORDS else "_" for t in tokens]
    return skeleton

def jaccard(skeleton, other):
    a, b = set(skeleton), set(other)
    return len(a & b) / len(a | b) if a | b else 0.0

def main():
    # vector database
    pg = psycopg.connect("dbname=text2sql")
    register_vector(pg)

    two_skeleton_fail = 0
    two_skeleton_threshold = 0.85

    dev = json.load(open(SPIDER / "dev.json"))
    train = json.load(open(SPIDER / "train_spider.json"))
    random.seed(23)
    few_shot_examples = random.sample(train, EX_NUM)

    # create masked word list
    maskedWordList = buildMaskedMap()
    # clear table if re-embedding
    if args.reembed:
        pg.execute("TRUNCATE train_examples")
    count = pg.execute("SELECT count(*) FROM train_examples").fetchone()[0]
    if count == 0:
        # embed questions in vector database
        question_vectors = getEmbeddingVectors(["search_document: " + ex["question"] for ex in train]) 

        # embed masked questions in vector database
        masked_questions = [maskQuestion(ex["question"], maskedWordList[ex["db_id"]]) for ex in train]
        masked_vectors = getEmbeddingVectors(["search_document: " + mq for mq in masked_questions])

        rows = []
        for i, ex in enumerate(train):
            rows.append((i, ex["db_id"], ex["question"], ex["query"] ,question_vectors[i], masked_questions[i], masked_vectors[i]))


        with pg.cursor() as cur:
            cur.executemany(
                "INSERT INTO train_examples (id, db_id, question, query, q_emb, masked_question, masked_emb) VALUES (%s, %s, %s, %s, %s, %s, %s)", rows,
            )
        pg.commit()

    dev_vectors = getEmbeddingVectors(["search_query: " + ex["question"] for ex in dev])
    dev_masked = [maskQuestion(ex["question"], maskedWordList[ex["db_id"]]) for ex in dev]
    dev_masked_vectors = getEmbeddingVectors(["search_query: " + mq for mq in dev_masked])

    with open("gold.txt", "w") as g:
        with open("zero_shot.txt", "w") as z:
            with open("few_shot.txt", "w") as f:
                with open("quest_sim.txt", "w") as q:
                    with open("masked_quest.txt", "w") as m:
                        with open("two_skeleton.txt", "w") as s:
                            times = {"zero": 0.0, "few": 0.0, "quest": 0.0, "masked": 0.0, "skeleton": 0.0}
                            for i, ex in enumerate(dev):
                                db_id, question, gold_query = ex["db_id"], ex["question"], ex["query"]
                                con = sqlite3.connect(SPIDER / "database" / db_id / f"{db_id}.sqlite")

                                g.write(gold_query + "\t" + db_id + "\n")

                                schema = getSchema(con)
                                # zero-shot prompting
                                start = time.perf_counter()

                                zero_prompt = zeroShotPrompt(schema, question)

                                zero_shot = promptModel(zero_prompt)
                                zero_shot = zero_shot.strip().strip("`").removeprefix("sql").strip().strip("\n")

                                zero_shot = " ".join(zero_shot.split()) or "SELECT 1"

                                times["zero"] += time.perf_counter() - start

                                z.write(zero_shot + "\n")

                                # few-shot prompting
                                start = time.perf_counter()

                                few_prompt = fewShotPrompt(schema, question, few_shot_examples)
                                few_shot = promptModel(few_prompt)
                                few_shot = few_shot.strip().strip("`").removeprefix("sql").strip().strip("\n")

                                few_shot = " ".join(few_shot.split()) or "SELECT 1"

                                times["few"] += time.perf_counter() - start

                                f.write(few_shot + "\n")

                                # question similarity RAG
                                start = time.perf_counter()

                                retrieved = retrieveExamples(pg, dev_vectors[i])
                                qa_prompt = fewShotPrompt(schema, question, retrieved)
                                qa = promptModel(qa_prompt)
                                qa = qa.strip().strip("`").removeprefix("sql").strip().strip("\n")

                                qa = " ".join(qa.split()) or "SELECT 1"

                                times["quest"] += time.perf_counter() - start

                                q.write(qa + "\n")

                                # masked question RAG
                                start = time.perf_counter()

                                masked_retrieved = retrieveExamples(pg, dev_masked_vectors[i], column="masked_emb")
                                masked_prompt = fewShotPrompt(schema, question, masked_retrieved)
                                ma = promptModel(masked_prompt)
                                ma = ma.strip().strip("`").removeprefix("sql").strip().strip("\n")

                                ma = " ".join(ma.split()) or "SELECT 1"

                                times["masked"] += time.perf_counter() - start

                                m.write(ma + "\n")

                                # Two-Skeleton RAG
                                start = time.perf_counter()

                                two_skeleton_example = []
                                skeletonized = skeletonize(zero_shot)
                                two_masked_retrieved = retrieveExamples(pg, dev_masked_vectors[i], 50, column="masked_emb")
                                for masked in two_masked_retrieved:
                                    masked_skeleton = skeletonize(masked['query'])
                                    if jaccard(skeletonized, masked_skeleton) >= two_skeleton_threshold:
                                        two_skeleton_example.append(masked)
                                    if len(two_skeleton_example) == EX_NUM:
                                        break
                                if(len(two_skeleton_example) < EX_NUM):
                                    two_skeleton_fail += 1

                                    for example in two_masked_retrieved:
                                        if example not in two_skeleton_example:
                                            two_skeleton_example.append(example)
                                        if len(two_skeleton_example) >= EX_NUM:
                                            break

                                two_skeleton_prompt = fewShotPrompt(schema, question, two_skeleton_example)

                                ts = promptModel(two_skeleton_prompt)

                                ts = ts.strip().strip("`").removeprefix("sql").strip().strip("\n")

                                ts = " ".join(ts.split()) or "SELECT 1"

                                times["skeleton"] += time.perf_counter() - start

                                s.write(ts + "\n")

                                con.close()

                                if (i + 1) % 50 == 0:
                                    print(f"{i + 1}/{len(dev)} done, backfills so far: {two_skeleton_fail}", flush=True)

    with open("times.txt", "w") as t:
        for name, total in times.items():
            t.write(f"{name}: {total:.1f}s total, {total / len(dev):.2f}s per question\n")

        t.write(f"two_skeleton backfills: {two_skeleton_fail}/{len(dev)} ({two_skeleton_fail / len(dev):.1%})\n")

if __name__ == "__main__":
    main()