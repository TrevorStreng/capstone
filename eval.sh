#!/bin/bash
for f in zero_shot few_shot quest_sim masked_quest two_skeleton; do
  echo "=== $f ==="
  python test-suite-sql-eval/evaluation.py --gold gold.txt --pred $f.txt \
    --db spider_data/database --table spider_data/tables.json --etype all 2>/dev/null
done | grep -v -E '^(easy|medium|hard|extra) (pred|gold): ' | cat -s > results1_14b.txt