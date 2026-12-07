import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent import Trace, clarify_options


def trace(sqls, groups):
    drafts = [SimpleNamespace(sql=q, interpretation=f"reading {i}", assumptions=[]) for i, q in enumerate(sqls)]
    return Trace("ok", "", drafts=drafts, groups=groups)


class ClarifyOptions(unittest.TestCase):
    def test_only_the_differing_clause_in_numeric_order(self):
        sqls = [f"SELECT COUNT(*) FROM loans WHERE amount > {a} AND status = 'default'" for a in (20000, 15000, 25000)]
        labels = [l for _, l in clarify_options(trace(sqls, [[0], [1], [2]]))]
        self.assertEqual(labels, ["amount > 15000", "amount > 20000", "amount > 25000"])

    def test_columns_keep_cluster_order_and_duplicates_merge(self):
        sqls = ["SELECT Artist_Name FROM singer", "SELECT Performer_Name FROM singer", "SELECT Artist_Name FROM singer"]
        labels = [l for _, l in clarify_options(trace(sqls, [[0, 2], [1]]))]
        self.assertEqual(labels, ["show Artist_Name", "show Performer_Name"])

    def test_unparseable_sql_falls_back_to_wording(self):
        sqls = ["SELECT 1 UNION SELECT 2", "SELECT 3"]
        labels = [l for _, l in clarify_options(trace(sqls, [[0], [1]]))]
        self.assertEqual(labels, ["reading 0", "reading 1"])


if __name__ == "__main__":
    unittest.main()
