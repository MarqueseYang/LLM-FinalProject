import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "experiments")]
import unittest

import numpy as np
import pandas as pd

from detection import analyze


def frame(asks):
    # asks: {strategy: (asks on ambiguous, asks on clear)} for 4 databases x (1 ambiguous + 1 clear)
    rows = []
    for d in range(4):
        for amb in (True, False):
            for s, (a, c) in asks.items():
                rows.append(dict(strategy=s, db_id=f"d{d}", label=amb,
                                 group="ambiguous_divergent" if amb else "clear",
                                 ask=int(a if amb else c)))
    return pd.DataFrame(rows)


class DetectionTests(unittest.TestCase):
    def test_point_estimates_and_prevalence(self):
        f = frame({"S0": (0, 0), "S1": (1, 1), "S4": (1, 0)})
        ci, diffs, prev = analyze([f, f], boots=50)
        row = ci.set_index("strategy")
        self.assertAlmostEqual(row.loc["S1", "precision"], 0.5)
        self.assertAlmostEqual(row.loc["S1", "f1"], 2 / 3)
        self.assertAlmostEqual(row.loc["S4", "unnecessary_on_clear"], 0.0)
        self.assertTrue(np.isnan(row.loc["S0", "precision"]))
        p = prev.set_index(["prevalence", "strategy"])
        # Always-ask precision equals the prevalence; recall does not move.
        self.assertAlmostEqual(p.loc[(0.2, "S1"), "precision"], 0.2)
        self.assertAlmostEqual(p.loc[(0.2, "S1"), "recall"], 1.0)
        self.assertAlmostEqual(p.loc[(0.5, "S1"), "f1"], 2 / 3)
        d = diffs.set_index("b").loc["S1"]
        self.assertAlmostEqual(d.precision, 0.5)
        self.assertTrue(d.precision_excludes_0)


if __name__ == "__main__":
    unittest.main()
