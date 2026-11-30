import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src")]
import unittest

from models import Draft, Drafts, Live, Readings


class FakeChat:
    """Returns scripted readings; each generation call returns `short` fewer drafts than requested."""
    def __init__(self, readings, short=0):
        self.readings, self.short, self.calls = readings, short, []

    def call(self, stage, instruction, payload, cls):
        self.calls.append((stage, payload))
        if cls is Readings:
            return Readings(readings=[{"interpretation": r} for r in self.readings])
        n = payload["n"]
        tag = payload.get("reading", "plain")
        return Drafts(candidates=[Draft(interpretation="model label", assumptions=[], sql=f"SELECT '{tag}', {i}")
                                  for i in range(max(0, n - self.short))])


class PerReadingTests(unittest.TestCase):
    def test_slots_split_across_readings_most_likely_first(self):
        chat = FakeChat(["A", "B"])
        drafts = Live(chat, style="per-reading").generate({"question": "q"}, 5)
        self.assertEqual([d.interpretation for d in drafts], ["A"] * 3 + ["B"] * 2)
        self.assertEqual([p["n"] for s, p in chat.calls if s == "generate"], [3, 2])

    def test_duplicates_dropped_and_capped_at_n(self):
        model = Live(FakeChat(["A", "a ", "B", "C", "D"]), style="per-reading")
        drafts = model.generate({"question": "q"}, 3)
        self.assertEqual(model.last_readings, ["A", "B", "C"])
        self.assertEqual([d.interpretation for d in drafts], ["A", "B", "C"])

    def test_short_answers_padded_to_n(self):
        drafts = Live(FakeChat(["A"], short=3), style="per-reading").generate({"question": "q"}, 5)
        self.assertEqual(len(drafts), 5)
        self.assertEqual({d.interpretation for d in drafts}, {"A"})

    def test_empty_generations_fall_back_to_plain_call(self):
        chat = FakeChat(["A", "B"], short=99)
        model = Live(chat, style="per-reading")
        drafts = model.generate({"question": "q"}, 5)
        self.assertIsNone(model.last_readings)
        self.assertEqual(chat.calls[-1][1]["n"], 5)
        self.assertEqual(len(drafts), 0)  # the fallback call itself returned nothing here; prepare() reports it


if __name__ == "__main__":
    unittest.main()
