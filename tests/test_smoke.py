"""Demo smoke tests and a live-mode integration test against a local mock LLM server.

No API key or network access is needed.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "experiments")]

import http.server
import json
import os
import subprocess
import threading
import unittest
from tempfile import TemporaryDirectory
from unittest import mock

PY = sys.executable


def run(*args, env=None):
    return subprocess.run([PY, *args], cwd=_ROOT, env=env, capture_output=True, text=True, check=True)


class OfflinePipeline(unittest.TestCase):
    def test_collect_report_figures(self):
        run("src/fixtures.py")
        with TemporaryDirectory() as tmp:
            ev, out = Path(tmp) / "ev.jsonl", Path(tmp) / "m"
            run("experiments/collect.py", "--out", str(ev))
            self.assertEqual(len(ev.read_text(encoding="utf8").splitlines()), 5)
            run("experiments/report.py", str(ev), "--k", "4", "--out", str(out))
            run("experiments/figures.py", str(out))
            import pandas as pd
            summary = pd.read_csv(out / "summary.csv").set_index("strategy")
            # Known values for the five hand-built demo items.
            self.assertAlmostEqual(summary.loc["S0", "ex"], 0.5)
            self.assertAlmostEqual(summary.loc["S4", "ex"], 1.0)
            self.assertAlmostEqual(summary.loc["S4", "ask_rate"], 0.4)
            self.assertTrue((out / "tradeoffs.png").exists())


class StreamlitApp(unittest.TestCase):
    def test_cli_demo_asks_and_answers(self):
        cli = [PY, str(_ROOT / "demo/cli.py"), "--fixed"]
        out = subprocess.run(cli + ["How many large loans are in default?"], input="2\n", text=True,
                             capture_output=True, check=True, cwd=_ROOT).stdout
        self.assertIn("The agent asks", out)
        self.assertIn("amount >= 25000", out.split("Answer")[-1])
        out = subprocess.run(cli + ["What is the average credit score of borrowers?"], text=True,
                             capture_output=True, check=True, cwd=_ROOT).stdout
        self.assertIn("Cannot be answered", out)

    def test_fixed_example_asks_clarification(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed")
        at = AppTest.from_file(str(_ROOT / "demo" / "app.py"), default_timeout=60).run()
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("Which interpretation did you mean?", [s.value for s in at.subheader])

    def test_singer_clarification_uses_benchmark_snapshot(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(_ROOT / "demo" / "app.py"), default_timeout=60).run()
        at.selectbox[0].select("singer").run()
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(list(at.table[0].value["votes"]), [3, 2])
        for option, column, first_name in [(0, "Artist_Name", "Susanne Klatten"),
                                           (1, "Performer_Name", "Abigail Johnson")]:
            at.radio[0].set_value(option).run()
            self.assertEqual(len(at.exception), 0)
            answer = at.dataframe[0].value
            self.assertEqual(list(answer.columns), [column])
            self.assertEqual(len(answer), 7)
            self.assertIn(first_name, answer[column].tolist())


class _MockLLM(http.server.BaseHTTPRequestHandler):
    """Answers every structured call the agent makes with a plausible JSON object."""
    fail_next = False
    choice_index = 0

    def log_message(self, *args):
        pass

    def do_POST(self):
        if _MockLLM.fail_next:
            _MockLLM.fail_next = False
            self.send_response(500)
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system, user = body["messages"][0]["content"], json.loads(body["messages"][1]["content"])
        if '"answerable"' in system:
            out = {"answerable": "credit" not in user["question"].lower(), "reason": "mock"}
        elif '"readings"' in system:
            q = user["question"].lower()
            texts = ["amount at least 10000", "amount at least 25000"] if "loan" in q else ["total at least 250"]
            out = {"readings": [{"interpretation": t} for t in texts]}
        elif '"candidates"' in system:
            n, q = user["n"], user["question"].lower()
            if "reading" in user:
                threshold = "25000" if "25000" in user["reading"] else "10000"
                sqls = ([f"SELECT COUNT(*) FROM loans WHERE status='default' AND amount>={threshold}"] * n
                        if "amount" in user["reading"] else ["SELECT COUNT(*) FROM orders WHERE total>=250"] * n)
            elif "loan" in q:
                sqls = ["SELECT COUNT(*) FROM loans WHERE status='default' AND amount>=10000"] * 2 + \
                       ["SELECT COUNT(*) FROM loans WHERE status='default' AND amount>=25000"] * (n - 2)
            else:
                sqls = ["SELECT COUNT(*) FROM orders WHERE total>=250"] * n
            out = {"candidates": [{"interpretation": s[-24:], "assumptions": [], "sql": s} for s in sqls]}
        elif '"keep"' in system:
            out = {"keep": True}
        elif '"ask"' in system:
            out = {"ask": True}
        elif '"index"' in system:
            out = {"index": _MockLLM.choice_index}
        else:
            out = user.get("candidate", {"interpretation": "r", "assumptions": [], "sql": "SELECT 1"})
        reply = {"model": "mock", "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                 "choices": [{"message": {"content": json.dumps(out)}}]}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


class LiveModeWithMockServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.HTTPServer(("127.0.0.1", 0), _MockLLM)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
                   "GEN_API_KEY": "test", "GEN_MODEL": "mock-gen", "GEN_BASE_URL": url,
                   "SIM_API_KEY": "test", "SIM_MODEL": "mock-sim", "SIM_BASE_URL": url,
                   "GEN_INPUT_PER_M": "1", "GEN_OUTPUT_PER_M": "2",
                   "SIM_INPUT_PER_M": "1", "SIM_OUTPUT_PER_M": "2"}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_live_collect_and_report(self):
        run("src/fixtures.py")
        with TemporaryDirectory() as tmp:
            ev = Path(tmp) / "live.jsonl"
            run("experiments/collect.py", "--mode", "live", "--data", "data/demo/demo.jsonl",
                "--out", str(ev), env=self.env)
            rows = [json.loads(s) for s in ev.read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(rows), 5)
            run("experiments/report.py", str(ev), "--k", "4", "--out", str(Path(tmp) / "m"), env=self.env)

    def test_per_reading_style_records_readings(self):
        run("src/fixtures.py")
        with TemporaryDirectory() as tmp:
            ev = Path(tmp) / "live.jsonl"
            run("experiments/collect.py", "--mode", "live", "--data", "data/demo/demo.jsonl",
                "--gen-style", "per-reading", "--out", str(ev), env=self.env)
            rows = [json.loads(s) for s in ev.read_text(encoding="utf8").splitlines()]
            self.assertTrue(all(r["gen_style"] == "per-reading" for r in rows))
            loans = [r for r in rows if r["readings"] and len(r["readings"]) == 2]
            self.assertTrue(loans)
            # Two readings that return different results become two clusters (3 + 2 of 5 slots).
            self.assertTrue(any(sorted(len(g) for g in r["groups"]) == [2, 3] for r in loans))
            run("experiments/report.py", str(ev), "--k", "5", "--out", str(Path(tmp) / "m"), env=self.env)

    def test_out_of_range_simulator_choice_is_recorded_not_fatal(self):
        run("src/fixtures.py")
        _MockLLM.choice_index = 99  # a provider that ignores the schema bound
        try:
            with TemporaryDirectory() as tmp:
                ev = Path(tmp) / "live.jsonl"
                run("experiments/collect.py", "--mode", "live", "--data", "data/demo/demo.jsonl",
                    "--out", str(ev), env=self.env)
                rows = [json.loads(s) for s in ev.read_text(encoding="utf8").splitlines()]
                asked = [r for r in rows if r["invalid_choice"] is not None]
                self.assertTrue(asked and all(r["invalid_choice"] and r["choice"] == -1 for r in asked))
                run("experiments/report.py", str(ev), "--k", "4", "--out", str(Path(tmp) / "m"), env=self.env)
        finally:
            _MockLLM.choice_index = 0

    def test_service_failure_raises_clearly(self):
        from models import Chat, Gate
        with mock.patch.dict(os.environ, self.env):
            chat = Chat("GEN")
        _MockLLM.fail_next = True
        with self.assertRaises(Exception):
            chat.call("gate", "test", {"question": "q"}, Gate)


if __name__ == "__main__":
    unittest.main()
