"""One evidence record per example per run. Re-score immutable JSONL without new API calls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
from itertools import combinations

from agent import context, prepare, options
from db import equivalent, execute
from fixtures import Fixed, init, DEMO
from models import Chat, Choice, Live
from pydantic import Field, ValidationError, create_model


def read_lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf8").splitlines() if s.strip()]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_pairs(rows, root):
    pairs = defaultdict(list)
    for row in rows:
        if row.get("pair_id") is not None:
            pairs[row["pair_id"]].append(row)
    for pair_id, members in pairs.items():
        if len(members) != 2 or {r["category"] for r in members} != {"ambiguous", "clear"}:
            raise ValueError(f"Pair {pair_id} needs one ambiguous question and its clear rewrite")
        a, b = members
        if a["db_id"] != b["db_id"] or (root/a["db"]).resolve() != (root/b["db"]).resolve():
            raise ValueError(f"Pair {pair_id} uses different databases")
        targets = []
        for row in members:
            gold, target, _, _ = gold_info(row, root/row["db"])
            targets.append(gold[target])
        if not equivalent(*targets, ordered=any(result.ordered for result in targets)):
            raise ValueError(f"Pair {pair_id} has different intended answers")


def measure(fn, client=None):
    start = perf_counter()
    offset = len(client.events) if client else 0
    value = fn()
    events = client.events[offset:] if client else []
    costs = [e["usd"] for e in events]
    return value, {"seconds": perf_counter()-start, "usd": sum(costs) if None not in costs else None, "calls": events}


def gold_info(row, path):
    category = row["category"]
    if category not in {"ambiguous", "clear", "unanswerable"}:
        raise ValueError("Unknown category "+category)
    if category == "unanswerable":
        return [], None, None, category
    gold = [execute(path, sql) for sql in row["gold_sql"]]
    target = row["target"]
    if type(target) is not int or not 0 <= target < len(gold) or not row["intent"].strip():
        raise ValueError("Supply a valid intended reading, gold SQL and intent for "+row["id"])
    if category == "clear":
        return gold, target, False, "clear"
    if len(gold) < 2:
        return gold, target, None, "ambiguous_unknown"
    different = any(not equivalent(a, b, ordered=a.ordered or b.ordered) for a, b in combinations(gold, 2))
    return gold, target, different, "ambiguous_divergent" if different else "ambiguous_agreeing"


def collect(row, root, model, user, args):
    path = root / row["db"]
    gold, target, label, group = gold_info(row, path)
    generator = getattr(model, "chat", None)
    def make():
        if hasattr(model, "last_readings"):
            model.last_readings = None
        ctx = context(path, row["domain"], row["question"])
        trace = prepare(model, path, ctx, args.n, args.rounds)
        return ctx, trace, options(trace, not args.no_previews)
    (ctx, trace, opts), shared = measure(make, generator)
    stage = {"shared": shared}
    judgments = {"S2": None, "S3": None}
    chosen = -1
    if trace.groups and not args.generation_only:
        for s in judgments:
            judgments[s], stage[s] = measure(lambda: model.judge(ctx, s), generator)
        def pick():
            if target is None:  # Unanswerable row passed the gate: simulator may reject all options.
                intent = row.get("intent") or row["question"]
            else:
                intent = row["intent"]
            if user is None:
                return next((i for i, o in enumerate(opts) if o["label"] == intent), -1)
            public = [{k: v for k, v in opt.items() if k != "candidate"} for opt in opts]
            # Bound the index by the number of options so constrained decoding cannot go out of range.
            bounded = create_model("Choice", __base__=Choice, index=(int, Field(ge=-1, le=len(opts) - 1)))
            return user.call("choose", "Act as the user with the given private intent. Pick the zero-based "
                             "index of the option whose meaning matches your intent, even if it is worded "
                             "differently. Choose -1 only if no option is consistent with your intent. Return JSON.", {
                             "question": row["question"], "intent": intent, "options": public}, bounded).index
        started, offset = perf_counter(), len(user.events) if user else 0
        try:
            chosen, stage["choose"] = measure(pick, user)
        except ValidationError:
            chosen = None  # provider ignored the bound; recorded and scored as "no option selected"
            calls = user.events[offset:] if user else []
            stage["choose"] = {"seconds": perf_counter() - started, "calls": calls,
                               "usd": None if not calls or None in [c["usd"] for c in calls] else sum(c["usd"] for c in calls)}
        if chosen is None or not -1 <= chosen < len(opts):
            invalid_choice = True
            chosen = -1
        else:
            invalid_choice = False
    hits = [[equivalent(result, g, ordered=g.ordered) for g in gold] for result in trace.results]
    covered = [any(h[j] for h in hits) for j in range(len(gold))]
    def hit(idx):
        return None if target is None else bool(idx is not None and hits[idx][target])
    default = trace.groups[0][0] if trace.groups else None
    selected = opts[chosen]["candidate"] if chosen >= 0 else None
    return {"id": row["id"], "db_id": row["db_id"], "domain": row["domain"], "question": row["question"],
            "pair_id": row.get("pair_id"), "source_category": row.get("source_category"),
            "item_digest": fingerprint(row), "bank_digest": getattr(args, "bank_digest", None),
            "expected_items": getattr(args, "expected_items", None),
            "intent": row.get("intent"), "group": group, "label": label, "n": args.n, "rounds": args.rounds,
            "mode": args.mode, "icl": args.icl, "gen_style": args.gen_style, "run": args.run, "seed": args.run if args.mode == "live" else None, "generation_only": args.generation_only,
            "model": generator.model if generator else "fixed", "user_model": user.model if user else "fixed/unused",
            "previews": not args.no_previews, "status": trace.status, "reason": trace.reason,
            "history": trace.history, "groups": trace.groups, "options": opts, "judge": judgments,
            "option_hits": [hit(o["candidate"]) for o in opts], "choice": chosen,
            "invalid_choice": invalid_choice if not args.generation_only and trace.groups else None, "default_hit": hit(default), "asked_hit": hit(selected),
            "gold_coverage": sum(covered)/len(covered) if covered else None,
            "readings": getattr(model, "last_readings", None),
            "target_covered": covered[target] if target is not None else None, "stages": stage}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["demo","live"], default="demo")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--n", type=int, choices=[3,5,8], default=5)
    p.add_argument("--rounds", type=int, choices=[0,1,2], default=2)
    p.add_argument("--icl", choices=["zero","few","retrieved","cot"], default="zero")
    p.add_argument("--gen-style", choices=["default","enumerate","per-reading"], default="default",
                   help="enumerate: ask the generator to spread candidates across distinct readings; "
                        "per-reading: list readings first, then one generation call per reading")
    p.add_argument("--bank", type=Path)
    p.add_argument("--no-previews", action="store_true")
    p.add_argument("--generation-only", action="store_true", help="ICL pilot: score S0 and skip judges + simulator")
    p.add_argument("--resume", action="store_true",
                   help="if --out exists from an interrupted run with the same settings, keep its records "
                        "and collect only the missing items")
    args = p.parse_args()
    if args.mode == "demo":
        if args.data or args.icl != "zero":
            p.error("Demo uses fixed fixtures only. Use live mode for benchmark data and ICL.")
        init()
        args.data = DEMO/"demo.jsonl"
        model, user = Fixed(), None
    else:
        if not args.data or (args.icl in {"few","retrieved"} and not args.bank):
            p.error("Live mode needs --data; few-shot modes also need --bank")
        bank = read_lines(args.bank) if args.bank else []
        args.bank_digest = fingerprint(bank) if args.icl in {"few", "retrieved"} else None
        model = Live(Chat("GEN"), args.icl, bank, args.gen_style)
        model.chat.seed = args.run  # independent, reproducible sampling per run
        user = None if args.generation_only else Chat("SIM")
        if user and model.chat.model == user.model:
            p.error("Choose a simulator model from a different model family")
    rows = read_lines(args.data)
    args.expected_items = len(rows)
    if len({r["id"] for r in rows}) != len(rows):
        p.error("Duplicate example IDs")
    validate_pairs(rows, args.data.parent)
    if args.mode == "live" and args.bank:
        if {r["db_id"] for r in rows} & {ex["db_id"] for ex in bank}:
            p.error("Example bank and evaluation data overlap by db_id")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and args.out.exists():
        text = args.out.read_text(encoding="utf8")
        if text and not text.endswith("\n"):  # job killed mid-write: drop the partial last line
            args.out.write_text(text[:text.rfind("\n") + 1], encoding="utf8")
        previous = read_lines(args.out)
        settings = ("mode", "icl", "gen_style", "run", "n", "rounds", "generation_only", "previews", "model", "user_model")
        current = {"mode": args.mode, "icl": args.icl, "gen_style": args.gen_style, "run": args.run, "n": args.n,
                   "rounds": args.rounds, "generation_only": args.generation_only, "previews": not args.no_previews,
                   "model": model.chat.model if args.mode == "live" else "fixed",
                   "user_model": user.model if user else "fixed/unused"}
        for e in previous:
            if any(e.get(k) != current[k] for k in settings):
                p.error(f"{args.out} was collected with different settings; use a new --out")
        done = {e["id"] for e in previous}
        if not done <= {r["id"] for r in rows}:
            p.error(f"{args.out} contains items that are not in --data")
        print(f"resuming: {len(done)} of {len(rows)} items already in {args.out}")
    with args.out.open("a" if done else "x", encoding="utf8") as f:
        for row in rows:
            if row["id"] in done:
                continue
            try:
                evidence = collect(row, args.data.parent, model, user, args)
            except Exception as exc:
                raise RuntimeError(f"Stopped at {row['id']}. Prior completed records are in {args.out}.") from exc
            f.write(json.dumps(evidence, ensure_ascii=False, default=str)+"\n")
            f.flush()
    print(f"{len(rows)} evidence records -> {args.out}")
