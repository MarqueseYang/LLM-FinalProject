"""Database-disjoint split with proportional category sampling within each partition."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from collect import read_lines, gold_info


def sample(rows, limit, rng):
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    total = len(rows)
    limit = min(total,limit)
    counts = {k:int(limit*len(v)/total) for k,v in categories.items()}
    remainder = sorted(counts,key=lambda k:limit*len(categories[k])/total-counts[k],reverse=True)
    for k in remainder[:limit-sum(counts.values())]:
        counts[k] += 1
    chosen = [r for k,v in categories.items() for r in rng.sample(v,counts[k])]
    rng.shuffle(chosen)
    return chosen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reviewed",type=Path)
    p.add_argument("--test",type=int,default=300)
    p.add_argument("--dev",type=int,default=40)
    p.add_argument("--seed",type=int,default=42)
    args = p.parse_args()
    rng = random.Random(args.seed)
    rows = read_lines(args.reviewed)
    dbs = sorted({r["db_id"] for r in rows})
    if len(dbs)<2 or min(args.test,args.dev)<1:
        p.error("Need >=2 databases and positive sample sizes")
    rng.shuffle(dbs)
    dev_db = set(dbs[:max(1,round(len(dbs)*.25))])
    for name, subset, limit in [("dev",[r for r in rows if r["db_id"] in dev_db],args.dev),
                                ("test",[r for r in rows if r["db_id"] not in dev_db],args.test)]:
        selected = sample(subset,limit,rng)
        for r in selected:
            gold_info(r,args.reviewed.parent/r["db"])
        with (args.reviewed.parent/(name+".jsonl")).open("x",encoding="utf8") as f:
            for r in selected:
                f.write(json.dumps(r,ensure_ascii=False)+"\n")
        print(name,len(selected),"requested",limit, {k:sum(r["category"]==k for r in selected)
                                                      for k in ("clear","ambiguous","unanswerable")})
