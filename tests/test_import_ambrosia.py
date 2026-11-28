"""AMBROSIA importer on a tiny synthetic CSV with the real column layout."""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "experiments")]

import csv
import sqlite3
import subprocess
import unittest
from tempfile import TemporaryDirectory

from collect import gold_info, read_lines, validate_pairs

COLS = ['', 'question', 'gold_queries', 'question_type', 'ambig_type', 'db_dump', 'interpretation_type',
        'ambig_question', 'ambig_queries', 'domain', 'db_config', 'db_file', 'is_ambiguous', 'split']


def make(tmp):
    rows = []
    for k in range(8):
        typ = ["scope", "attachment", "vague"][k % 3]
        name = f"{typ}_db{k}"
        dbf = f"data/{typ}/Banking/{name}/{name}.sqlite"
        (tmp / dbf).parent.mkdir(parents=True)
        con = sqlite3.connect(tmp / dbf)
        con.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, kind TEXT, a INT, b INT)")
        con.executemany("INSERT INTO t(kind,a,b) VALUES (?,?,?)",
                        [("x" if i % 2 else "y", i, i * (k + 1)) for i in range(6)])
        con.commit()
        con.close()
        readings = ["SELECT a FROM t\r\nWHERE kind = 'x'", "SELECT b FROM t WHERE kind = 'x'"]
        split = "few_shot_examples" if k == 7 else "test"
        base = dict.fromkeys(COLS, "")
        base.update(ambig_type=typ, domain="Banking", db_config="2cols", db_file=dbf, split=split)
        rows.append({**base, "question": f"Ambiguous {k}?", "gold_queries": "\n".join(readings),
                     "question_type": "ambig", "is_ambiguous": "True"})
        for j, r in enumerate(readings):
            # second reading of db1 differs in text and only matches by execution result
            gold = "SELECT t.b FROM t WHERE t.kind='x'" if (k == 1 and j == 1) else r.replace("\r\n", " ") + ";"
            rows.append({**base, "question": f"Rewrite {k}.{j}", "gold_queries": gold, "question_type": "unambig",
                         "ambig_question": f"Ambiguous {k}?", "ambig_queries": str(readings), "is_ambiguous": "False"})
    with open(tmp / "data" / "ambrosia.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)


class ImportAmbrosia(unittest.TestCase):
    def test_pairs_targets_and_disjoint_split(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make(tmp)
            out = tmp / "out"
            subprocess.run([sys.executable, "experiments/import_ambrosia.py", "--csv", str(tmp / "data" / "ambrosia.csv"),
                            "--out", str(out), "--dev-questions", "2", "--test-questions", "5"],
                           cwd=_ROOT, check=True, capture_output=True, text=True)
            dbs = {}
            for split in ("dev", "test"):
                rows = read_lines(out / f"{split}.jsonl")
                validate_pairs(rows, out)  # each pair: same db, same intended answer
                self.assertEqual(sum(r["category"] == "ambiguous" for r in rows),
                                 sum(r["category"] == "clear" for r in rows))
                for r in rows:
                    gold_info(r, out / r["db"])
                dbs[split] = {r["db_id"] for r in rows}
            self.assertFalse(dbs["dev"] & dbs["test"])
            bank = read_lines(out / "train_bank.jsonl")
            self.assertTrue(bank and not ({b["db_id"] for b in bank} & (dbs["dev"] | dbs["test"])))


if __name__ == "__main__":
    unittest.main()
