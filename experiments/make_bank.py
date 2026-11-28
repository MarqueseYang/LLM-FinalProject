"""Build few-shot examples from Spider *training* questions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import json
from pathlib import Path
import random
from db import schema

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_json",type=Path)
    p.add_argument("database_dir",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=150)
    a=p.parse_args()
    rows=json.loads(a.train_json.read_text(encoding="utf8"))
    selected=random.Random(42).sample(rows,min(len(rows),a.count))
    with a.out.open("x",encoding="utf8") as f:
        for r in selected:
            db=r["db_id"]
            example={"db_id":db,"schema":schema(a.database_dir/db/(db+".sqlite")),
                     "question":r["question"],"sql":r["query"]}
            f.write(json.dumps(example,ensure_ascii=False)+"\n")
