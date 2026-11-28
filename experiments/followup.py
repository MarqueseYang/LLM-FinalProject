"""Audit sampling or paired preview ablation on a saved collection."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import json
import random
from pathlib import Path
from collect import measure, read_lines
from models import Chat, Choice


def choose_without_preview(e, user):
    opts = [{k:v for k,v in o.items() if k!="preview"} for o in e["options"]]
    if not opts:
        return
    def pick():
        if user is None:
            return next((i for i,o in enumerate(opts) if o["label"]==e["intent"]),-1)
        return user.call("choose", "Act as the user with the given private intent. Choose the closest "
                         "matching option, zero-based. If none fits, choose -1. Return JSON.", {
                         "question":e["question"], "intent":e["intent"] or e["question"],
                         "options":[{k:v for k,v in o.items() if k!="candidate"} for o in opts]}, Choice).index
    choice, stage = measure(pick,user)
    if not -1<=choice<len(opts):
        raise ValueError("Invalid choice")
    e.update(options=opts,choice=choice,asked_hit=(e["option_hits"][choice] if choice>=0 else
                                                  (False if e["default_hit"] is not None else None)))
    e["stages"]["choose"] = stage


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["audit","hide-previews"])
    p.add_argument("trace",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=read_lines(a.trace)
    if not rows or any(r["generation_only"] for r in rows):
        p.error("Input must contain clarification interactions")
    if a.action=="audit":
        interactions=[r for r in rows if r["options"]]
        rows=random.Random(42).sample(interactions,min(50,len(interactions)))
        rows=[{**{k:r[k] for k in ["id","db_id","question","intent","options","choice"]},
               "human_option":None,"choice_matches_intent":None,"error_type":"","notes":""} for r in rows]
    else:
        if not all(r["previews"] for r in rows):
            p.error("Use the original collection with previews enabled")
        user=Chat("SIM") if rows[0]["mode"]=="live" else None
        if user and any(r["user_model"]!=user.model for r in rows):
            p.error("Keep the original simulator model")
        for r in rows:
            choose_without_preview(r,user)
            r["previews"]=False
    with a.out.open("x",encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(a.out,len(rows))
