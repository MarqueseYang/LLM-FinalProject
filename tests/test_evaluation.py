import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "experiments")]
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from aggregate import checked_runs
from collect import validate_pairs
from db import Result, clusters
from report import paired_controls, predictions


class EvaluationTests(unittest.TestCase):
    def test_mixed_order_compares_observed_rows(self):
        def result(values, ordered):
            return Result(("value",), [(v,) for v in values], ordered)

        a = result([1, 1, 2], True)
        b = result([1, 1, 2], False)
        c = result([2, 1, 1], False)
        self.assertEqual(clusters([a, b, c]), [[0, 1], [2]])
        self.assertEqual(clusters([b, c]), [[0, 1]])

    def test_pair_checks_target_before_collection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with closing(sqlite3.connect(root/"db.sqlite")) as con:
                con.execute("CREATE TABLE items(id INTEGER)")
            a = dict(id="a", pair_id="p", db="db.sqlite", db_id="db", category="ambiguous",
                     gold_sql=["SELECT 1", "SELECT 2"], target=1, intent="Two")
            b = dict(a, id="b", category="clear", gold_sql=["SELECT 2"], target=0)
            validate_pairs([a, b], root)
            with self.assertRaisesRegex(ValueError, "different intended answers"):
                validate_pairs([dict(a, target=0), b], root)
            with self.assertRaisesRegex(ValueError, "rewrite"):
                validate_pairs([a], root)

    def test_rewrite_delta_and_mixed_runs(self):
        common = dict(n=5, rounds=2, mode="demo", run=1, generation_only=True, icl="zero",
                      db_id="db", domain="demo", pair_id="p", groups=[[0]], label=False,
                      judge={"S2": None, "S3": None}, stages={"shared": {"seconds": 0, "usd": 0}},
                      status="ok", target_covered=False, gold_coverage=0, question="q")
        a = dict(common, id="a", group="ambiguous_divergent", label=True, default_hit=False)
        b = dict(common, id="b", group="clear", default_hit=True)
        pairs = paired_controls(predictions([a, b], 4))
        self.assertEqual(pairs[["ask_change", "ex_change"]].values.tolist(), [[0, 1]])
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("one", "two")]
            for path, row in zip(paths, [a, dict(a, run=2, rounds=0)]):
                path.write_text(json.dumps(row), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "one configuration"):
                checked_runs(paths)


if __name__ == "__main__":
    unittest.main()
