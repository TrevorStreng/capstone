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

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("MODEL", "qwen2.5-coder:7b")
SPIDER = Path(os.environ.get("SPIDER_DIR", Path.home() / "capstone/spider_data"))
EMBEDDING_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

parser = argparse.ArgumentParser(description='text to sql comaprison tool')
# parser.add_argument('--eval', choices=["quick", "official"], default="official")
parser.add_argument('--reembed', action='store_true')
args = parser.parse_args()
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

def retrieveExamples(pg, vector, k=3):
    with pg.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT question, query FROM train_examples ORDER BY q_emb <=> %s LIMIT %s", (vector, k))
        return cur.fetchall()

def main():
    # vector database
    pg = psycopg.connect("dbname=text2sql")
    register_vector(pg)

    dev = json.load(open(SPIDER / "dev.json"))[:100]
    train = json.load(open(SPIDER / "train_spider.json"))
    random.seed(23)
    few_shot_examples = random.sample(train, 3)

    # clear table if re-embedding
    if args.reembed:
        pg.execute("TRUNCATE train_examples")
    count = pg.execute("SELECT count(*) FROM train_examples").fetchone()[0]
    if count == 0:
    # embed questions in vector database
        question_vectors = getEmbeddingVectors(["search_document: " + ex["question"] for ex in train])  
        rows = []
        for i, ex in enumerate(train):
            rows.append((i, ex["db_id"], ex["question"], ex["query"] ,question_vectors[i]))

        with pg.cursor() as cur:
            cur.executemany(
                "INSERT INTO train_examples (id, db_id, question, query, q_emb) VALUES (%s, %s, %s, %s, %s)", rows,
            )
        pg.commit()

    dev_vectors = getEmbeddingVectors(["search_query: " + ex["question"] for ex in dev])

    with open("gold.txt", "w") as g:
        with open("zero_shot.txt", "w") as z:
            with open("few_shot.txt", "w") as f:
                with open("quest_sim.txt", "w") as q:
                    for i, ex in enumerate(dev):
                        db_id, question, gold_query = ex["db_id"], ex["question"], ex["query"]
                        con = sqlite3.connect(SPIDER / "database" / db_id / f"{db_id}.sqlite")

                        g.write(gold_query + "\t" + db_id + "\n")

                        schema = getSchema(con)
                        # zero-shot prompting
                        zero_prompt = zeroShotPrompt(schema, question)

                        zero_shot = promptModel(zero_prompt)
                        zero_shot = zero_shot.strip().strip("`").removeprefix("sql").strip().strip("\n")

                        zero_shot = " ".join(zero_shot.split()) or "SELECT 1"
                        z.write(zero_shot + "\n")

                        # few-shot prompting
                        few_prompt = fewShotPrompt(schema, question, few_shot_examples)
                        few_shot = promptModel(few_prompt)
                        few_shot = few_shot.strip().strip("`").removeprefix("sql").strip().strip("\n")

                        few_shot = " ".join(few_shot.split()) or "SELECT 1"
                        f.write(few_shot + "\n")

                        # question similarity RAG
                        retrieved = retrieveExamples(pg, dev_vectors[i])
                        qa_prompt = fewShotPrompt(schema, question, retrieved)
                        qa = promptModel(qa_prompt)
                        qa = qa.strip().strip("`").removeprefix("sql").strip().strip("\n")

                        qa = " ".join(qa.split()) or "SELECT 1"
                        q.write(qa + "\n")

                        con.close()

if __name__ == "__main__":
    main()