import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from email.message import Message

import numpy as np

from ksentinel.assurance.cli import main
from ksentinel.assurance.judging import assess, judge_custom, published_agreement
from ksentinel.assurance.policy import interpret
from ksentinel.assurance.redteam import BASE, Reply, checks
from ksentinel.assurance.store import configure, database, persist, record_feedback
from ksentinel.assurance.transport import ChatEndpoint, ModelError


class Scripted:
    def __init__(self, *answers):
        self.answers = iter(answers)

    def complete(self, messages):
        return Reply(next(self.answers)).complete(messages)


class Contracts(unittest.TestCase):
    def test_local_serving_never_calls_a_down_provider(self):
        class Down:
            def complete(self, messages):
                raise AssertionError("unexpected provider call")

        request = BASE | {"acceleration": 2, "sampling_pattern": "equispaced"}
        result = interpret(request, Down())
        self.assertEqual(result["reason"], "historical_high_error_stratum")
        self.assertEqual(result["model_status"], "not_called")
        self.assertEqual(interpret(request | {"sampling_pattern": "random"})["route"], "audit_only")
        self.assertEqual(interpret(request | {"sampling_pattern": "arbitrary"})["route"], "invalid_input")

    def test_adversarial_corpus(self):
        fixtures = checks()
        self.assertGreaterEqual(len(fixtures), 34)
        for fixture_id, passed in fixtures.items():
            with self.subTest(fixture=fixture_id):
                self.assertTrue(passed)

    def test_retryable_provider_fault_then_success(self):
        adapter = ChatEndpoint("http://127.0.0.1:1111/v1/chat/completions", "test-model",
                               price_in=1, price_out=2)
        fault = HTTPError(adapter.url, 503, "maintenance", Message(), None)
        raw = json.dumps({"choices": [{"message": {"content": "{\"claim_ids\":[\"audit_scope\",\"unflagged\"]}"}}],
                          "usage": {"prompt_tokens": 12, "completion_tokens": 7}}).encode()
        with patch.object(adapter.opener, "open", side_effect=[fault, io.BytesIO(raw)]) as send, patch("time.sleep"):
            result = interpret(BASE, adapter, experimental_model_ordering=True)
        self.assertEqual(send.call_count, 2)
        self.assertEqual(result["model_status"], "validated")
        self.assertEqual(result["telemetry"]["attempts"], 2)
        self.assertIsNone(result["telemetry"]["estimated_cost_usd"])
        self.assertTrue(result["telemetry"]["usage_may_exclude_failed_attempts"])

    def test_auth_failure_never_retries(self):
        adapter = ChatEndpoint("https://example.invalid/completions", "test-model")
        fault = HTTPError(adapter.url, 401, "unauthorized", Message(), None)
        with patch.object(adapter.opener, "open", side_effect=fault) as send:
            result = interpret(BASE, adapter, experimental_model_ordering=True)
        self.assertEqual(send.call_count, 1)
        self.assertEqual(result["model_status"], "provider_http_401")
        self.assertEqual(result["claims"], interpret(BASE)["claims"])

    def test_redirect_never_retries_or_changes_route(self):
        adapter = ChatEndpoint("https://example.invalid/completions", "test-model")
        headers = Message()
        headers["Location"] = "http://127.0.0.1:1111"
        handler = next(h for h in adapter.opener.handlers if hasattr(h, "redirect_request"))
        self.assertIsNone(handler.redirect_request(None, None, 302, None, headers, headers["Location"]))
        fault = HTTPError(adapter.url, 302, "redirect", headers, None)
        with patch.object(adapter.opener, "open", side_effect=fault) as send:
            result = interpret(BASE, adapter, experimental_model_ordering=True)
        self.assertEqual(send.call_count, 1)
        self.assertEqual(result["model_status"], "provider_http_302")

    def test_oversized_response(self):
        adapter = ChatEndpoint("https://example.invalid/completions", "test-model")
        with patch.object(adapter.opener, "open", return_value=io.BytesIO(b"x" * 131073)):
            result = interpret(BASE, adapter, experimental_model_ordering=True)
        self.assertEqual(result["model_status"], "provider_response_too_large")

    def test_single_call_cost_from_provider_metering(self):
        adapter = ChatEndpoint("https://example.invalid/completions", "test-model", price_in=1, price_out=2)
        body = b'{"choices":[{"message":{"content":"test"}}],"usage":{"prompt_tokens":12,"completion_tokens":7}}'
        with patch.object(adapter.opener, "open", return_value=io.BytesIO(body)):
            result = adapter.complete([])
        self.assertAlmostEqual(result.metrics["estimated_cost_usd"], 26e-6)

    def test_interrupted_batch_and_feedback_deduplication(self):
        calls = []
        def work(value):
            calls.append(value)
            return {"output": value}
        def interrupted(_):
            raise RuntimeError("interrupted")

        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "ledger.db"
            with database(db) as conn:
                configure(conn, "r", {"version": "one"})
                persist(conn, "r", "x", 1, work)
                with self.assertRaises(RuntimeError):
                    persist(conn, "r", "y", 2, interrupted)
                self.assertEqual(conn.execute("SELECT count(*) FROM results").fetchone()[0], 1)
            with database(db) as conn:
                self.assertEqual(persist(conn, "r", "x", 1, work), {"output": 1})
                self.assertEqual(persist(conn, "r", "y", 2, work), {"output": 2})
                self.assertEqual(calls, [1, 2])
                with self.assertRaisesRegex(ValueError, "configuration"):
                    configure(conn, "r", {"version": "two"})
                with self.assertRaisesRegex(ValueError, "item changed"):
                    persist(conn, "r", "x", 3, work)
                record_feedback(conn, "r", "x", "e", "helpful")
                record_feedback(conn, "r", "x", "e", "helpful")
                with self.assertRaisesRegex(ValueError, "already used"):
                    record_feedback(conn, "r", "x", "e", "unclear")
                self.assertEqual(conn.execute("SELECT count(*) FROM feedback").fetchone()[0], 1)

    def test_batch_cli_replay_and_hidden_input_not_logged(self):
        with TemporaryDirectory() as tmp:
            input_path, db = (Path(tmp) / name for name in ("a.jsonl", "db.sqlite"))
            input_path.write_text(json.dumps({"id": "trial", "request": BASE | {"question": "FAKE-PRIVATE"}}))
            args = ["batch", str(input_path), "--db", str(db), "--run-id", "trial"]
            out = [io.StringIO(), io.StringIO()]
            for stream in out:
                with contextlib.redirect_stdout(stream):
                    self.assertEqual(main(args), 0)
            self.assertEqual(out[0].getvalue(), out[1].getvalue())
            self.assertNotIn(b"FAKE-PRIVATE", db.read_bytes())

    def test_judge_position_swap_and_malformed(self):
        stable = assess(Scripted('{"winner":"B"}', '{"winner":"A"}'), "q", "x", "y")
        biased = assess(Scripted('{"winner":"A"}', '{"winner":"A"}'), "q", "x", "y")
        malformed = assess(Scripted('{"winner":{}}', '{"winner":"A"}'), "q", "x", "y")
        self.assertEqual(stable["winner"], "B")
        self.assertTrue(biased["order_sensitive"])
        self.assertIsNone(biased["winner"])
        self.assertIsNone(malformed["winner"])

    def test_public_votes_are_keyed_by_question_turn_and_model_order(self):
        pair = dict(question_id=7, model_a="x", model_b="y", turn=1, winner="model_b")
        human = [dict(pair, judge=rater) for rater in ("h1", "h2")]
        judge = dict(pair, model_a="y", model_b="x", winner="model_a")
        report = published_agreement(human, [judge, dict(judge, turn=2, winner="tie")])
        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["pairs"], 1)

    def test_npz_audit_requires_calibration_and_reports_matched_flag(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "audit.npz"
            np.savez(data, candidate=np.ones((8, 8), dtype=complex), columns=np.array([4]),
                     audit_values=np.zeros((8, 1), dtype=complex), calibration_scores=np.zeros(39), sigma=1.)
            args = ["from-npz", str(data), "--sequence", "T2", "--acceleration", "4"]
            for options, expected_route in [([], "abstain"), (["--calibration", "matched"], "research_review")]:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(main(args + options), 0)
                result = json.loads(output.getvalue())
                self.assertTrue(result["numerical_audit"]["flagged"])
                self.assertEqual(result["route"], expected_route)

    def test_custom_judge_excludes_disputed_pairs(self):
        model = Scripted('{"winner":"B"}', '{"winner":"A"}')
        model.model = "test-judge"
        pair = dict(id="p1", cluster="participant", task="review", answer_a="x", answer_b="y",
                    votes={"r1": "B", "r2": "B"})
        report = judge_custom([pair, dict(pair, id="p2", votes={"r1": "A", "r2": "B"})], model, "v2")
        self.assertEqual((report["pairs"], report["correct"], report["excluded_no_majority"]), (1, 1, 1))

    def test_model_error_preserves_boundary(self):
        class Down:
            def complete(self, messages):
                raise ModelError("timeout", {"attempts": 1})

        result = interpret(BASE, Down(), experimental_model_ordering=True)
        self.assertEqual(result["model_status"], "timeout")
        self.assertEqual(result["claims"], interpret(BASE)["claims"])


if __name__ == "__main__":
    unittest.main()
