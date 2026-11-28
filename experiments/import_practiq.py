"""Run inside the *official PRACTIQ* environment, after its stage 2."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def category_of(value):
    value = value.lower()
    if value == "answerable":
        return "clear"
    if value.startswith("ambiguous"):
        return "ambiguous"
    if value.startswith(("unanswerable", "nonexistent", "unsupported")):
        return "unanswerable"
    raise ValueError("Inspect unmapped category: "+value)


def export(args):
    sys.path.insert(0, str((args.repo/"src").resolve()))
    from custom_sql_engine import DbWithModification
    # Use a fresh directory so that snapshot files cannot be mixed between exports.
    args.out.mkdir(parents=True,exist_ok=False)
    folder = args.out/"databases"
    folder.mkdir()
    with args.source.open(encoding="utf8") as source, (args.out/"review.jsonl").open("w",encoding="utf8") as dst:
        for i, line in enumerate(source,1):
            if not line.strip():
                continue
            row = json.loads(line)
            category = category_of(row["ambiguousUnanswerableCategory"])
            dbid = row["db_id"]
            if Path(dbid).name != dbid or dbid in {".",".."}:
                raise ValueError("Invalid db_id")
            mod = row.get("schemaModification",{})
            sig = hashlib.sha256(json.dumps(mod,sort_keys=True).encode()).hexdigest()[:16]
            path = folder/f"{dbid}-{sig}.sqlite"
            if not path.exists():
                if not (args.databases/dbid/(dbid+".sqlite")).is_file():
                    raise FileNotFoundError(dbid)
                db = DbWithModification(db_id_name=dbid, database_main_dir=str(args.databases),
                                        schema_modification=mod)
                try:
                    db.in_memory_conn.commit()
                    with closing(sqlite3.connect(path)) as con:
                        db.in_memory_conn.backup(con)
                finally:
                    db.close()
            turns = row["finalConversation"]
            q = turns[0]["USER"]
            sql = [row["query"]] if category == "clear" else []
            # Original Spider query is not automatically the gold for the rewritten question.
            out = {"id":f"practiq-{i}","db_id":dbid,"db":path.relative_to(args.out).as_posix(),
                   "domain":dbid,"category":category,"question":q,"gold_sql":sql,
                   "target":0 if sql else None,"intent":q if category!="ambiguous" else "",
                   "source_category":row["ambiguousUnanswerableCategory"],
                   "source_conversation":turns,"source_line":i}
            dst.write(json.dumps(out,ensure_ascii=False)+"\n")
    print("Review review.jsonl against the official source before splitting. Ambiguous targets require annotation.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo","databases","source","out"):
        p.add_argument("--"+flag,required=True,type=Path)
    export(p.parse_args())
