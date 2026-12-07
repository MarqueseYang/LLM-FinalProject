"""Command-line demo: the same pipeline as demo/app.py, for a terminal (e.g. an HPC web terminal).

  python demo/cli.py                       # live model from GEN_* variables, banking database, S4, k = 5
  python demo/cli.py --fixed               # prepared candidates (no model), for a quick check
  python demo/cli.py --domain retail --strategy S0 "How many large orders did we receive?"

With no question argument it asks for questions in a loop; an empty line quits.
You play the user: when the agent asks, type the number of the reading you meant (0 = none).
"""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent import STRATEGIES, clarify_options, context, decision, prepare
from fixtures import DATABASES, EXAMPLES, Fixed, init

WIDTH = 100


def short(text, n=WIDTH):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def table(columns, rows, limit=5):
    cells = [list(map(str, columns))] + [[str(v) for v in r] for r in rows[:limit]]
    widths = [min(30, max(len(row[i]) for row in cells)) for i in range(len(columns))]
    lines = ["  " + " | ".join(c[:w].ljust(w) for c, w in zip(row, widths)) for row in cells]
    lines.insert(1, "  " + "-+-".join("-" * w for w in widths))
    if len(rows) > limit:
        lines.append(f"  … {len(rows) - limit} more rows")
    return "\n".join(lines)


def rows_text(rows, n=3):
    shown = [str(r[0]) if len(r) == 1 else "(" + ", ".join(map(str, r)) + ")" for r in rows[:n]]
    return ", ".join(shown) + (" …" if len(rows) > n else "") if rows else "no rows"


def ask_choice(n):
    while True:
        raw = input(f"\nYour choice [1-{n}, 0 = none of these]: ").strip()
        if raw.isdigit() and 0 <= int(raw) <= n:
            return int(raw)
        print("  Please type one of the listed numbers.")


def run(model, domain, question, strategy, k):
    path = DATABASES[domain]
    ctx = context(path, domain, question)
    print(f"\n» {question}")
    print("  Checking the schema, generating 5 candidate queries, executing and verifying them…", flush=True)
    start = time.time()
    trace = prepare(model, path, ctx)
    print(f"  done in {time.time() - start:.1f} s")
    if trace.status != "ok":
        label = "Cannot be answered from this database" if trace.status == "unanswerable" else "No usable query"
        print(f"\n{label}: {short(trace.reason, 300)}")
        return
    print("\nCandidates that passed execution and verification:")
    for i, (draft, res) in enumerate(zip(trace.drafts, trace.results), 1):
        print(f"  {i}. {short(draft.interpretation, 80)}\n     {short(draft.sql, 96)}  → {len(res.rows)} row(s)")
    print("\nGrouped by execution result:")
    for g, group in enumerate(trace.groups, 1):
        res = trace.results[group[0]]
        print(f"  group {g}: {len(group)} of {len(trace.drafts)} candidates → {short(rows_text(res.rows), 60)}")
    judges = ([model.judge(ctx, s) for s in ("S2", "S3")]
              if strategy in {"S2", "S3", "S5-AND", "S5-OR"} else [None, None])
    sizes = [len(g) for g in trace.groups]
    asking = decision(strategy, sizes, k, *judges)
    if strategy in {"S4", "S5-AND", "S5-OR"}:
        print(f"\n{strategy}: largest group has {max(sizes)} of 5 votes; asks unless it has at least k = {k}.")
    if asking:
        pairs = clarify_options(trace)
        opts, labels = [o for o, _ in pairs], [l for _, l in pairs]
        try:   # names the unclear phrase for the person; the decision does not use it
            focus = model.focus(ctx, labels)
            phrase = focus.phrase.strip().strip('"\'')
            unclear = (f"\u201c{phrase}\u201d \u2014 " if phrase and phrase.casefold() in question.casefold() else "") + focus.question.strip()
        except Exception:
            unclear = ""
        print("\nThe agent asks: " + (f"unclear: {unclear}" if unclear else "which of these did you mean?"))
        for i, (o, label) in enumerate(zip(opts, labels), 1):
            print(f"  {i}. {short(label, 90)}" + ("" if label == o["label"] else f"\n     ({short(o['label'], 90)})"))
        pick = ask_choice(len(opts))
        if pick == 0:
            print("\nNo matching reading: the agent does not answer.")
            return
        idx = opts[pick - 1]["candidate"]
    else:
        print("\nDecision: answer directly from the largest group.")
        idx = trace.groups[0][0]
    res = trace.results[idx]
    print(f"\nAnswer\n  SQL: {short(trace.drafts[idx].sql, 300)}\n{table(res.columns, res.rows)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="?")
    p.add_argument("--domain", choices=sorted(EXAMPLES), default="banking")
    p.add_argument("--strategy", choices=STRATEGIES, default="S4")
    p.add_argument("--k", type=int, default=5, choices=range(1, 6))
    p.add_argument("--fixed", action="store_true", help="prepared candidates instead of a live model")
    a = p.parse_args()
    init()
    if a.fixed:
        model = Fixed()
    else:
        try:
            from models import Chat, Live
            model = Live(Chat("GEN"))
        except KeyError as e:
            sys.exit(f"Live model not configured: set {e} (and GEN_BASE_URL, GEN_API_KEY, GEN_MODEL), or use --fixed.")
    print(f"Clarify Before You Query · {a.domain} database · strategy {a.strategy}, k = {a.k} · "
          f"{'prepared candidates' if a.fixed else 'live model ' + model.chat.model}")
    questions = [a.question] if a.question else None
    if questions is None:
        print("Example questions:\n" + "\n".join(f"  - {q}" for q in EXAMPLES[a.domain]))
    while True:
        try:
            q = questions.pop(0) if questions else (None if a.question else input("\nQuestion (empty line to quit): ").strip())
        except EOFError:
            return
        if not q:
            return
        try:
            run(model, a.domain, q, a.strategy, a.k)
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as e:
            print(f"\nThe run failed: {short(e, 300)}\nTry again, or rerun with --fixed.")


if __name__ == "__main__":
    main()
