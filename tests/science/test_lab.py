"""Scientific service invariants exercised through a real local HTTP server."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scitmax.client import LabClient, LabClientError
from scitmax.lab import LabError, LabStore, make_server


def make_spec() -> dict:
    return {
        "schema_version": "scitmax.instance.v1", "instance_id": "unit-episode-001",
        "family_id": "test-family", "family_version": "1.0.0", "seed": 7,
        "evidence_mode": "measured_replay",
        "public": {
            "title": "Budgeted assay allocation", "objective": "Find a supported hit",
            "candidates": [{"id": name} for name in ("initial", "a", "b", "c")],
            "assays": [{"id": "activity", "cost": 1, "unit": "relative activity", "description": "Measured activity"}],
            "initial_observations": [{"candidate_id": "initial", "assay_id": "activity", "value": 0.2, "unit": "relative activity", "source_record_id": "row-initial", "evidence_id": "initial-evidence"}],
            "success": {"minimum_activity": 0.8},
        },
        "private": {"outcomes": {
            "a": {"activity": {"value": 0.9, "source_record_id": "row-a"}},
            "b": {"activity": {"value": 0.4, "source_record_id": "row-b"}},
            "c": {"activity": {"value": 0.7, "source_record_id": "row-c"}},
        }, "audit_secret": "NEVER_RETURN_THIS"},
        "lab": {"budget": 3, "max_rounds": 5, "max_batch_size": 3, "max_requests": 128, "deadline_seconds": 600},
        "provenance": {"source_id": "unit-data", "observation_kind": "historical_measurement", "licence": "CC0", "source_release": "1"},
    }


def experiment(candidate_id: str = "a", mean: float = 0.5) -> dict:
    return {"candidate_id": candidate_id, "assay_id": "activity", "prediction": {"mean": mean}}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class LabHTTPTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.state_dir = Path(self.directory.name) / "state"
        self.spec = make_spec()
        self.clock = Clock()
        self.server = None
        self.thread = None

    def start(self):
        self.server = make_server(self.spec, self.state_dir, clock=self.clock)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.client = LabClient(self.url, timeout=5)

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=5)
            self.server = None

    def tearDown(self):
        self.stop()
        self.directory.cleanup()

    def assert_error(self, code: str, function, *args, **kwargs):
        with self.assertRaises(LabClientError) as context:
            function(*args, **kwargs)
        self.assertEqual(context.exception.code, code)
        return context.exception

    def freeze(self):
        return LabStore(self.state_dir, clock=self.clock).freeze()

    def test_public_description_and_pre_result_commitment(self):
        self.start()
        description = self.client.describe()
        self.assertNotIn("private", description)
        self.assertNotIn("NEVER_RETURN_THIS", json.dumps(description))
        self.assertNotIn('"value": 0.9', json.dumps(description))
        self.assertIn({"candidate_id": "a", "assay_id": "activity"}, description["availability"])
        self.assert_error("invalid_experiment", self.client.commit, [{"candidate_id": "a", "assay_id": "activity"}], idempotency_key="missing-prediction")
        commit = self.client.commit([experiment()], hypothesis="Candidate a is likely active", idempotency_key="round-1")
        before = self.client.history()
        self.assertEqual(before["observations"], [])
        self.assertEqual(before["commits"][0]["experiments"][0]["prediction"], {"mean": 0.5})
        self.assert_error("results_unavailable", self.client.results, commit["commit_id"])
        self.client.run(commit["commit_id"])
        observations = self.client.results(commit["commit_id"])
        self.assertEqual(observations[0]["value"], 0.9)
        self.assertEqual(observations[0]["observation_kind"], "historical_measurement")
        self.assertEqual(observations[0]["evidence_id"], observations[0]["observation_id"])

    def test_concurrent_same_key_commits_and_runs_are_idempotent(self):
        self.start()
        with ThreadPoolExecutor(max_workers=8) as pool:
            commits = list(pool.map(lambda _: self.client.commit([experiment()], idempotency_key="same"), range(16)))
        self.assertEqual(len({item["commit_id"] for item in commits}), 1)
        commit_id = commits[0]["commit_id"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: self.client.run(commit_id), range(16)))
        self.assertEqual(self.client.budget()["budget_used"], 1)
        history = self.client.history()
        self.assertEqual(history["rounds_used"], 1)
        self.assertEqual(len(history["commits"]), 1)
        self.assertEqual(len(history["observations"]), 1)
        self.assert_error("idempotency_conflict", self.client.commit, [experiment(mean=0.6)], idempotency_key="same")

    def test_atomic_reservation_under_competing_requests(self):
        self.spec["lab"]["budget"] = 1
        self.start()
        def attempt(number):
            try:
                return self.client.observe([experiment("abc"[number % 3])], idempotency_key=f"attempt-{number}")
            except LabClientError as exc:
                return exc.code
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(attempt, range(12)))
        budget = self.client.budget()
        self.assertLessEqual(budget["budget_used"], 1)
        self.assertTrue(any(isinstance(item, list) for item in outcomes))
        self.assertEqual(len(self.client.history()["observations"]), 1)
        self.assertTrue(all(isinstance(item, list) or item in {"unresolved_round", "budget_exceeded", "round_limit"} for item in outcomes))

    def test_invalid_batches_reserve_nothing_and_duplicate_pairs_fail(self):
        self.spec["lab"]["budget"] = 1
        self.start()
        self.assert_error("budget_exceeded", self.client.commit, [experiment("a"), experiment("b")], idempotency_key="too-expensive")
        self.assert_error("duplicate_measurement", self.client.commit, [experiment("a"), experiment("a")], idempotency_key="duplicate")
        budget = self.client.budget()
        self.assertEqual(budget["budget_used"], 0)
        self.assertEqual(budget["rounds_used"], 0)
        self.assertEqual(self.client.history()["commits"], [])

    def test_repeats_preserve_evidence_and_cost_no_new_credits_but_take_a_round(self):
        self.spec["lab"]["max_rounds"] = 2
        self.start()
        first = self.client.observe([experiment()], idempotency_key="first")[0]
        repeated = self.client.observe([experiment()], idempotency_key="repeat")[0]
        self.assertEqual(first["value"], repeated["value"])
        self.assertEqual(first["evidence_id"], repeated["evidence_id"])
        self.assertEqual(repeated["cost"], 0)
        self.assertTrue(repeated["repeated"])
        budget = self.client.budget()
        self.assertEqual(budget["budget_used"], 1)
        self.assertEqual(budget["rounds_used"], 2)
        self.assert_error("round_limit", self.client.commit, [experiment()], idempotency_key="third")
        # Retrying the original request is still the original round.
        self.assertEqual(self.client.commit([experiment()], idempotency_key="first")["round"], 1)

    def test_initial_observation_repeat_is_free_and_preserves_id(self):
        self.start()
        observation = self.client.observe([experiment("initial")], idempotency_key="initial-repeat")[0]
        self.assertEqual(observation["cost"], 0)
        self.assertEqual(observation["evidence_id"], "initial-evidence")
        self.assertEqual(observation["value"], 0.2)
        self.assertEqual(self.client.history()["observations"], [])

    def test_one_unresolved_round_and_finish_cannot_skip_execution(self):
        self.start()
        self.client.commit([experiment()], idempotency_key="pending")
        self.assert_error("unresolved_round", self.client.commit, [experiment("b")], idempotency_key="later")
        self.assert_error("unresolved_round", self.client.finish, {"/app/output/submission.json": "a" * 64})
        receipt = self.freeze()
        ledger = json.loads((self.state_dir / "ledger.json").read_text())
        self.assertEqual(ledger["commits"][0]["status"], "cancelled")
        self.assertEqual(ledger["budget_used"], 1)
        self.assertEqual(receipt["health"], "healthy")
        self.assertIsNone(receipt["finish"])

    def test_finish_hashes_and_admin_freeze_bind_exact_snapshot(self):
        self.start()
        self.client.observe([experiment()], idempotency_key="round")
        hashes = {"/app/output/submission.json": hashlib.sha256(b"submission").hexdigest(), "/app/output/report.md": hashlib.sha256(b"report").hexdigest()}
        accepted = self.client.finish(hashes)
        self.assertEqual(accepted["finish"], hashes)
        self.assertEqual(self.client.finish(hashes), accepted)
        self.assert_error("finish_conflict", self.client.finish, {"/app/output/submission.json": "f" * 64})
        self.assert_error("episode_closed", self.client.commit, [experiment("b")], idempotency_key="late")
        receipt = self.freeze()
        ledger_bytes = (self.state_dir / "ledger.json").read_bytes()
        self.assertEqual(receipt["ledger_sha256"], hashlib.sha256(ledger_bytes).hexdigest())
        ledger = json.loads(ledger_bytes)
        self.assertEqual(ledger["episode_nonce"], receipt["episode_nonce"])
        self.assertEqual(receipt["finish"], hashes)
        self.assertTrue(receipt["closed"])
        self.assertEqual(self.freeze(), receipt)
        self.assertEqual((self.state_dir / "ledger.json").read_bytes(), ledger_bytes)
        self.assert_error("episode_closed", self.client.history)
        self.assertEqual(self.client.finish(hashes), accepted)

    def test_restart_preserves_nonce_cost_commit_and_deadline(self):
        self.start()
        description = self.client.describe()
        commit = self.client.commit([experiment()], idempotency_key="persistent")
        deadline = self.client.budget()["deadline_at"]
        self.stop()
        self.clock.now += 10
        self.start()
        self.assertEqual(self.client.describe()["episode_nonce"], description["episode_nonce"])
        self.assertEqual(self.client.budget()["deadline_at"], deadline)
        self.assertEqual(self.client.commit([experiment()], idempotency_key="persistent")["commit_id"], commit["commit_id"])
        self.client.run(commit["commit_id"])
        self.assertEqual(self.client.results(commit["commit_id"])[0]["value"], 0.9)
        self.assertEqual(self.client.budget()["budget_used"], 1)
        different = copy.deepcopy(self.spec)
        different["seed"] = 99
        with self.assertRaisesRegex(ValueError, "different immutable spec"):
            LabStore(self.state_dir, different)

    def test_server_deadline_blocks_new_measurements_and_persists(self):
        self.spec["lab"]["deadline_seconds"] = 2
        self.start()
        self.clock.now += 3
        self.assert_error("deadline_exceeded", self.client.commit, [experiment()], idempotency_key="late")
        self.assert_error("deadline_exceeded", self.client.finish, {"/app/output/submission.json": "a" * 64})
        self.assertEqual(self.client.budget()["seconds_remaining"], 0)
        receipt = self.freeze()
        self.assertEqual(receipt["health"], "healthy")
        self.assertIsNone(receipt["finish"])

    def test_request_ceiling_cannot_prevent_valid_finish_or_grow_journal(self):
        self.spec["lab"]["max_requests"] = 2
        self.start()
        self.client.describe()
        self.client.budget()
        for _ in range(5):
            self.assert_error("request_limit", self.client.history)
            self.assert_error("request_limit", self.client.finish, {"/etc/passwd": "a" * 64})
        self.client.finish({"/app/output/submission.json": "a" * 64})
        receipt = self.freeze()
        ledger = json.loads((self.state_dir / "ledger.json").read_text())
        self.assertEqual(ledger["request_count"], 2)
        self.assertEqual(len(ledger["events"]), 3)  # initialized, finished, frozen
        self.assertIsNotNone(receipt["finish"])

    def test_supported_missing_outcome_is_infrastructure_error_not_zero(self):
        self.spec["private"]["outcomes"]["b"]["activity"] = None
        self.start()
        commit = self.client.commit([experiment("a"), experiment("b")], idempotency_key="batch")
        error = self.assert_error("infrastructure_error", self.client.run, commit["commit_id"])
        self.assertEqual(error.status, 503)
        history = self.client.history()
        self.assertEqual(history["observations"], [])  # All-or-nothing publication.
        self.assertEqual(history["health"], "infrastructure_error")
        self.assertEqual(history["commits"][0]["status"], "infrastructure_error")
        self.assertEqual(self.freeze()["health"], "infrastructure_error")

    def test_unsupported_pair_is_rejected_without_marking_infrastructure_unhealthy(self):
        self.start()
        self.assert_error("unsupported_measurement", self.client.commit, [experiment("unknown")], idempotency_key="bad")
        history = self.client.history()
        self.assertEqual(history["budget_used"], 0)
        self.assertEqual(history["health"], "healthy")
        self.assertEqual(history["observations"], [])

    def test_forecast_and_finish_validation_reject_nonfinite_and_unsafe_inputs(self):
        self.start()
        self.assert_error("invalid_prediction", self.client.commit, [experiment(mean=True)], idempotency_key="boolean")
        self.assert_error("invalid_prediction", self.client.commit, [experiment(mean=10 ** 500)], idempotency_key="huge")
        self.assert_error("invalid_finish", self.client.finish, {"/app/output/../state/ledger.json": "a" * 64})
        self.assert_error("invalid_finish", self.client.finish, {"/app/output/submission.json": "not-a-hash"})
        self.assertEqual(self.client.budget()["budget_used"], 0)

    def test_no_http_administrative_or_private_file_endpoints(self):
        self.start()
        for path in ("/freeze", "/private", "/state", "/query?sql=select", "/../../private/spec.json"):
            request = Request(self.url + path, method="GET")
            with self.assertRaises(HTTPError) as context:
                urlopen(request, timeout=5)
            error = json.loads(context.exception.read())
            self.assertFalse(error["ok"])
            self.assertNotIn("NEVER_RETURN_THIS", json.dumps(error))
        self.assertFalse(self.client.budget()["closed"])

    def test_malformed_http_json_is_bounded_and_does_not_break_server(self):
        self.start()
        for payload in (b'{"mean":NaN}', b'{invalid', b'[]'):
            request = Request(self.url + "/commit", data=payload, method="POST", headers={"Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as context:
                urlopen(request, timeout=5)
            self.assertEqual(context.exception.code, 400)
        self.assertEqual(self.client.budget()["request_count"], 4)
        self.assertEqual(self.client.history()["observations"], [])

    def test_admin_cli_can_export_after_server_shutdown(self):
        self.start()
        self.client.observe([experiment()], idempotency_key="round")
        self.stop()
        result = subprocess.run([sys.executable, "-m", "scitmax.lab", "freeze", "--state-dir", str(self.state_dir)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertEqual(receipt["instance_id"], self.spec["instance_id"])
        self.assertTrue((self.state_dir / "ledger.json").is_file())
        self.assertTrue((self.state_dir / "finalized.json").is_file())


if __name__ == "__main__":
    unittest.main()
