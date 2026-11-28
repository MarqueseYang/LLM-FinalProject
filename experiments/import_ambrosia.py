"""Convert AMBROSIA (Saparina & Lapata, NeurIPS 2024) into this repo's JSONL format.

AMBROSIA's ambrosia.csv has one row per *ambiguous* question (question_type=ambig) and one row per
*interpretation* (question_type=unambig). An interpretation row carries its own rewritten question and
gold SQL, plus the original ambiguous question (ambig_question) and the SQL of every reading
(ambig_queries). We build, for each ambiguous question:

  * one `ambiguous` row: the original question, gold_sql = all readings, target = one reading chosen
    with a fixed seed, intent = that reading's rewrite (the simulated user's private intent);
  * one `clear` row: the rewrite of the same reading, linked by `pair_id` (paired control).

Each database is copied into <out>/databases/ so every path is relative to the output JSONL.
Dev/test are split by database (no database in both), whole pairs at a time, stratified by ambiguity
type. Do NOT run split.py on this output: it samples single rows and would break pairs.

The authors ask that the data is not uploaded to GitHub or the HF Hub; <out> is git-ignored.

Usage (repo root, CPU node):
  bash hpc/py.sh experiments/import_ambrosia.py --csv /scratch/$USER/clarify-sql/data/data/ambrosia.csv \
       --out data/ambrosia --dev-questions 20 --test-questions 150
"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]
import argparse
import ast
import csv
from collections import Counter, defaultdict
import hashlib
import json
import random
import re
import shutil

from db import equivalent, execute, schema

csv.field_size_limit(sys.maxsize)


def norm_sql(sql):
    return re.sub(r"\s+", " ", sql.replace("\r", " ")).strip().rstrip(";").strip().lower()


def parse_list(text):
    text = (text or "").strip()
    if not text:
        return []
    for parse in (ast.literal_eval, json.loads):
        try:
            value = parse(text)
            if isinstance(value, (list, tuple)):
                return [str(v).replace("\r\n", "\n").strip() for v in value]
        except (ValueError, SyntaxError):
            continue
    return [text.replace("\r\n", "\n").strip()]


def run(path, sql):
    try:
        return execute(path, sql)
    except Exception:  # noqa: BLE001 - any failure means the gold query is unusable
        return None


def find_target(gold_list, results, sql, path):
    """Index of `sql` among the readings: exact text first, then execution result."""
    key = norm_sql(sql)
    for i, g in enumerate(gold_list):
        if norm_sql(g) == key:
            return i
    res = run(path, sql)
    if res is None:
        return None
    for i, r in enumerate(results):
        if r is not None and equivalent(res, r, ordered=res.ordered or r.ordered):
            return i
    return None


def load_groups(csv_path, root, split):
    groups = defaultdict(list)
    stats = Counter()
    with open(csv_path, encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split") != split:
                continue
            stats["rows"] += 1
            if row.get("question_type") != "unambig":
                stats["ambig_rows"] += 1
                continue
            if not (row.get("ambig_question") or "").strip():
                stats["unambig_without_ambig_question"] += 1
                continue
            groups[(row["ambig_question"].strip(), row["db_file"])].append(row)
    return groups, stats


def build(groups, root, stats, seed):
    rng = random.Random(seed)
    items = []
    for (ambig_q, db_file), rewrites in sorted(groups.items()):
        path = root / db_file
        if not path.is_file():
            stats["missing_db"] += 1
            continue
        gold_list = parse_list(rewrites[0]["ambig_queries"])
        if len(gold_list) < 2:
            stats["fewer_than_2_readings"] += 1
            continue
        results = [run(path, g) for g in gold_list]
        if any(r is None for r in results):
            stats["gold_exec_error"] += 1
            continue
        matched = []
        for rw in rewrites:
            t = find_target(gold_list, results, rw["gold_queries"], path)
            if t is None:
                stats["rewrite_not_matched"] += 1
            else:
                matched.append((t, rw))
        if not matched:
            stats["no_matched_rewrite"] += 1
            continue
        target, rewrite = rng.choice(sorted(matched, key=lambda m: m[0]))
        divergent = any(not equivalent(a, b, ordered=a.ordered or b.ordered)
                        for i, a in enumerate(results) for b in results[i + 1:])
        items.append(dict(ambig_q=ambig_q, db_file=db_file, gold=gold_list, target=target,
                          rewrite=rewrite, divergent=divergent))
    return items


def db_name(db_file):
    p = Path(db_file)
    return f"{p.stem}-{hashlib.sha256(db_file.encode()).hexdigest()[:6]}"


def rows_for(n, item):
    rw = item["rewrite"]
    name = db_name(item["db_file"])
    common = {"db_id": name, "db": f"databases/{name}.sqlite", "domain": rw.get("domain") or name,
              "pair_id": f"ambrosia-{n}", "source": "ambrosia", "ambig_type": rw.get("ambig_type"),
              "db_config": rw.get("db_config"), "interpretation_type": rw.get("interpretation_type")}
    intent = rw["question"].strip()
    amb = {"id": f"ambrosia-{n}-amb", **common, "category": "ambiguous", "question": item["ambig_q"],
           "gold_sql": item["gold"], "target": item["target"], "intent": intent,
           "source_category": f"ambiguous/{rw.get('ambig_type')}"}
    clear = {"id": f"ambrosia-{n}-clear", **common, "category": "clear", "question": intent,
             "gold_sql": [item["gold"][item["target"]]], "target": 0, "intent": intent,
             "source_category": "clear/rewrite"}
    return [amb, clear]


def stratified(items, k, rng):
    by = defaultdict(list)
    for it in items:
        by[it["rewrite"].get("ambig_type")].append(it)
    k = min(k, len(items))
    quota = {t: int(k * len(v) / len(items)) for t, v in by.items()}
    for t in sorted(by, key=lambda t: k * len(by[t]) / len(items) - quota[t], reverse=True)[:k - sum(quota.values())]:
        quota[t] += 1
    chosen = [it for t, v in sorted(by.items()) for it in rng.sample(v, quota[t])]
    rng.shuffle(chosen)
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--root", type=Path, help="folder that db_file paths are relative to "
                   "(default: the parent of the CSV's folder)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--dev-questions", type=int, default=20, help="ambiguous questions in dev (x2 rows)")
    p.add_argument("--test-questions", type=int, default=150, help="ambiguous questions in test (x2 rows)")
    p.add_argument("--dev-db-frac", type=float, default=0.25)
    p.add_argument("--bank", type=int, default=150, help="few-shot examples from split=few_shot_examples")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    root = a.root or a.csv.resolve().parent.parent
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "databases").mkdir()

    groups, stats = load_groups(a.csv, root, a.split)
    items = build(groups, root, stats, a.seed)
    stats["usable_questions"] = len(items)

    rng = random.Random(a.seed)
    dbs = sorted({it["db_file"] for it in items})
    rng.shuffle(dbs)
    dev_dbs = set(dbs[:max(1, round(len(dbs) * a.dev_db_frac))])
    splits = {"dev": stratified([it for it in items if it["db_file"] in dev_dbs], a.dev_questions, rng),
              "test": stratified([it for it in items if it["db_file"] not in dev_dbs], a.test_questions, rng)}

    n = 0
    used = set()
    for name, chosen in splits.items():
        with (a.out / f"{name}.jsonl").open("x", encoding="utf8") as f:
            for it in chosen:
                n += 1
                for row in rows_for(n, it):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                used.add(it["db_file"])
        print(f"{name}: {len(chosen)} ambiguous questions + {len(chosen)} clear rewrites = {2*len(chosen)} rows;",
              "ambig_type", dict(Counter(it['rewrite'].get('ambig_type') for it in chosen)),
              "| readings differ on data:", sum(it["divergent"] for it in chosen),
              "agree:", sum(not it["divergent"] for it in chosen))
    for db_file in sorted(used):
        shutil.copy2(root / db_file, a.out / "databases" / f"{db_name(db_file)}.sqlite")

    # Few-shot bank: interpretation rows from the few-shot split, on databases not used for evaluation.
    bank_rows = []
    eval_ids = {db_name(d) for d in used}
    with open(a.csv, encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("split") == "few_shot_examples" and row.get("question_type") == "unambig"
                    and db_name(row["db_file"]) not in eval_ids and (root / row["db_file"]).is_file()):
                bank_rows.append(row)
    rng.shuffle(bank_rows)
    with (a.out / "train_bank.jsonl").open("x", encoding="utf8") as f:
        for row in bank_rows[:a.bank]:
            f.write(json.dumps({"db_id": db_name(row["db_file"]), "schema": schema(root / row["db_file"]),
                                "question": row["question"].strip(),
                                "sql": row["gold_queries"].replace("\r\n", "\n").strip()},
                               ensure_ascii=False) + "\n")
    print(f"few-shot bank: {min(len(bank_rows), a.bank)} examples -> {a.out/'train_bank.jsonl'}")
    print("stats:", dict(stats))


if __name__ == "__main__":
    main()
