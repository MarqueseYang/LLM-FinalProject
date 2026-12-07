"""Prepared demo candidates, teaching fixtures and demo database locations."""
import json
import sqlite3
from pathlib import Path
from models import Focus, Draft, Gate

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo"
BANK = "How many large loans are in default?"
ORDERS = "How many large orders did we receive?"
COUNT = "How many loans are in default?"
SAME = "How many very large orders are there?"
MISSING = "What is the average credit score of borrowers?"
SINGER = "What are the names of the singers who are not French citizens?"
EXAMPLES = {"banking": [BANK, COUNT, MISSING], "retail": [ORDERS, SAME], "singer": [SINGER]}
DATABASES = {
    "banking": DEMO / "banking.sqlite",
    "retail": DEMO / "retail.sqlite",
    "singer": ROOT / "data" / "practiq" / "databases" / "practiq-b9-amb-09.sqlite",
}
CASES = {
    BANK: ("banking", "loans", "amount", "status='default' AND ", (10000, 25000)),
    ORDERS: ("retail", "orders", "total", "", (100, 250)),
    SAME: ("retail", "orders", "total", "", (300, 350))
}


def candidates(q):
    if q == SINGER:
        return [Draft(interpretation=f"Use {column} for the singer's name",
                      assumptions=[f"'names' refers to {column}"],
                      sql=f"SELECT {column} FROM singer WHERE Citizenship != 'France'")
                for column in ("Artist_Name", "Performer_Name")]
    if q == COUNT:
        return [Draft(interpretation="Count all defaulted loans", assumptions=[], sql=
                      "SELECT COUNT(*) FROM loans WHERE status='default'")]
    domain, table, col, where, thresholds = CASES[q]
    return [Draft(interpretation=f"Count {table} with {col} at least {v}", assumptions=[f"{col} >= {v}"],
                  sql=f"SELECT COUNT(*) FROM {table} WHERE {where}{col} >= {v}") for v in thresholds]


class Fixed:
    def gate(self, ctx):
        return Gate(answerable=ctx["question"] != MISSING, reason="Fixed demonstration answerability")

    def generate(self, ctx, n):
        ds = candidates(ctx["question"])
        return [ds[0 if i < (n+1)//2 else -1] for i in range(n)]

    def verify(self, ctx, draft):
        return True

    def revise(self, ctx, draft, observation):
        return draft

    def judge(self, ctx, strategy):
        return ctx["question"] in CASES

    def focus(self, ctx, differences):
        q = ctx["question"]
        if q == SINGER:
            return Focus(phrase="names", question="Which name do you mean: the artist name or the performer name?")
        word = "very large" if q == SAME else "large"
        return Focus(phrase=word, question=f"What amount counts as {word}?")


def init():
    root = DEMO
    root.mkdir(exist_ok=True)
    for domain, ddl, rows in [
        ("banking", "CREATE TABLE loans(id INTEGER PRIMARY KEY, amount INTEGER, status TEXT)",
         # Defaulted amounts are spread out so that the thresholds a model might pick for "large"
         # (10k, 15k, 18k, 20k, 25k, ...) return different counts and the agent has something to ask about.
         [(1, 12000, "default"), (2, 30000, "default"), (3, 15000, "paid"), (4, 8000, "default"),
          (5, 16000, "default"), (6, 19000, "default"), (7, 22000, "default"), (8, 27000, "default"),
          (9, 21000, "paid"), (10, 5000, "default")]),
        ("retail", "CREATE TABLE orders(id INTEGER PRIMARY KEY, total INTEGER, status TEXT)",
         [(1, 110, "paid"), (2, 270, "paid"), (3, 390, "refunded"), (4, 30, "paid")])
    ]:
        path = root / (domain+".sqlite")
        path.unlink(missing_ok=True)  # always rebuild, so an old copy never hides new demo rows
        with sqlite3.connect(path) as con:
            con.execute(ddl)
            con.executemany("INSERT INTO "+("loans" if domain=="banking" else "orders")+" VALUES (?,?,?)", rows)
    records = []
    for i, (q, domain, category) in enumerate([(BANK, "banking", "ambiguous"), (COUNT, "banking", "clear"),
            (MISSING, "banking", "unanswerable"), (ORDERS, "retail", "ambiguous"), (SAME, "retail", "ambiguous")]):
        ds = [] if q == MISSING else candidates(q)
        records.append({"id": f"demo-{i}", "db_id": domain, "db": domain+".sqlite", "domain": domain,
                        "question": q, "category": category, "gold_sql": [d.sql for d in ds],
                        "target": len(ds)-1 if ds else None,
                        "intent": ds[-1].interpretation if ds else ""})
    (root/"demo.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf8")
    return records


if __name__ == "__main__":
    init()
    print("Created data/demo/demo.jsonl and two SQLite databases.")
