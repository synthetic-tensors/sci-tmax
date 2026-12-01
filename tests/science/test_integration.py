"""Native packaging and real-HTTP reference-to-verifier integration.

No Docker claim is made by this suite. Native Harbor checks run when Harbor is
installed; the scientific episode tests use actual local HTTP and durable lab
state, with a separately loaded verifier spec and transferred output files.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from scitmax.client import LabClient
from scitmax.compiler import build_spec, compile_task, validate_task, write_catalog
from scitmax.contracts import public_view
from scitmax.families import get_family, names
from scitmax.io import digest, read_json, write_json
from scitmax.lab import LabStore, make_server
from scitmax.reference_runner import run as run_reference
from scitmax.verify import InfrastructureError, evaluate, write_result


ROOT = Path(__file__).resolve().parents[2]
VALIDATOR_SCRIPT = ROOT / "scripts/science/validate_harbor.py"
HAS_HARBOR = importlib.util.find_spec("harbor") is not None


@contextmanager
def episode(family="enzyme", seed=7, *, spec=None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        spec = build_spec(family, seed) if spec is None else spec
        task = compile_task(spec, root)
        state = root / "episode-state"
        server = make_server(spec, state)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            yield {
                "root": root, "spec": spec, "task": task, "state": state,
                "url": url, "client": LabClient(url), "output": root / "agent-output",
                "ledger": state / "ledger.json", "receipt": state / "finalized.json",
                "verifier_spec": task / "tests/private/spec.json",
            }
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def finish_data(ep, submission):
    ep["output"].mkdir(parents=True, exist_ok=True)
    write_json(ep["output"] / "submission.json", submission)
    (ep["output"] / "report.md").write_text("A bounded scientific report.\n")
    ep["client"].finish({f"/app/output/{name}": hashlib.sha256((ep["output"] / name).read_bytes()).hexdigest()
                         for name in ("submission.json", "report.md")})


def grade_episode(ep):
    LabStore(ep["state"]).freeze()
    return evaluate(ep["verifier_spec"], ep["ledger"], ep["receipt"], ep["output"])


class ScientificIntegrationTests(unittest.TestCase):
    def test_all_family_public_references_pass_real_http_and_binary_verification(self):
        for family in names():
            with self.subTest(family=family), episode(family) as ep:
                run_reference(ep["task"] / "environment/public/task.json", ep["output"], ep["url"])
                result = grade_episode(ep)
                self.assertEqual(result["reward"], 1, result)
                self.assertIs(type(result["reward"]), int)
                logs = ep["root"] / "verifier-logs"
                write_result(result, logs)
                self.assertEqual((logs / "reward.txt").read_text(), "1\n")
                self.assertFalse((logs / "reward.json").exists())
                self.assertTrue((logs / "metrics.json").is_file())
                self.assertTrue((logs / "ctrf.json").is_file())
                self.assertLessEqual(result["budget_used"], ep["spec"]["lab"]["budget"])
                self.assertLessEqual(result["rounds_used"], ep["spec"]["lab"]["max_rounds"])

    def test_noop_is_healthy_binary_zero_for_every_family(self):
        for family in names():
            with self.subTest(family=family), episode(family) as ep:
                result = grade_episode(ep)
                self.assertEqual(result["reward"], 0)
                self.assertTrue(result["checks"]["healthy_finalized_ledger"])
                self.assertFalse(result["checks"]["final_submission_committed"])
                write_result(result, ep["root"] / "logs")
                self.assertEqual((ep["root"] / "logs/reward.txt").read_text(), "0\n")

    def test_changed_committed_artifact_is_scored_zero(self):
        with episode() as ep:
            run_reference(ep["task"] / "environment/public/task.json", ep["output"], ep["url"])
            (ep["output"] / "submission.json").write_text('{"recommendations": []}\n')
            result = grade_episode(ep)
            self.assertEqual(result["reward"], 0)
            self.assertFalse(result["checks"]["committed_artifacts_match"])

    def test_corrupt_trusted_ledger_yields_no_reward_from_verifier_cli(self):
        with episode() as ep:
            run_reference(ep["task"] / "environment/public/task.json", ep["output"], ep["url"])
            LabStore(ep["state"]).freeze()
            ledger = read_json(ep["ledger"])
            ledger["budget_used"] += 1
            write_json(ep["ledger"], ledger)
            with self.assertRaises(InfrastructureError):
                evaluate(ep["verifier_spec"], ep["ledger"], ep["receipt"], ep["output"])
            logs = ep["root"] / "logs"
            result = subprocess.run([
                sys.executable, "-m", "scitmax.verify", "--spec", str(ep["verifier_spec"]),
                "--ledger", str(ep["ledger"]), "--receipt", str(ep["receipt"]),
                "--output", str(ep["output"]), "--logs", str(logs),
            ], cwd=ROOT, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((logs / "reward.txt").exists())
            self.assertFalse((logs / "reward.json").exists())
            self.assertTrue((logs / "infrastructure_error.json").exists())

    def test_mismatched_trusted_spec_is_infrastructure_error(self):
        with episode() as ep:
            LabStore(ep["state"]).freeze()
            changed = copy.deepcopy(ep["spec"])
            changed["private"]["unexpected_source_change"] = True
            altered_spec = ep["root"] / "altered-spec.json"
            write_json(altered_spec, changed)
            with self.assertRaises(InfrastructureError):
                evaluate(altered_spec, ep["ledger"], ep["receipt"], ep["output"])

    def test_malformed_trusted_receipt_is_infrastructure_error(self):
        with episode() as ep:
            LabStore(ep["state"]).freeze()
            for malformed in ([], None, {"schema_version": "unknown"}):
                with self.subTest(receipt=malformed):
                    write_json(ep["receipt"], malformed)
                    with self.assertRaises(InfrastructureError):
                        evaluate(ep["verifier_spec"], ep["ledger"], ep["receipt"], ep["output"])

    def test_unicode_source_text_uses_one_canonical_spec_hash(self):
        spec = build_spec("enzyme", 9)
        spec["provenance"]["source_id"] = "enzyme-α-µg"
        with episode(spec=spec) as ep:
            receipt = LabStore(ep["state"]).freeze()
            self.assertEqual(receipt["spec_sha256"], digest(spec))
            result = evaluate(ep["verifier_spec"], ep["ledger"], ep["receipt"], ep["output"])
            self.assertEqual(result["reward"], 0)

    def test_agent_client_and_public_context_exclude_private_assets(self):
        spec = build_spec("enzyme", 13)
        spec["private"]["audit_canary"] = "private-audit-needle-572faba0"
        with episode(spec=spec) as ep:
            public = read_json(ep["task"] / "environment/public/task.json")
            self.assertNotIn("private", public)
            self.assertNotIn("seed", public)
            self.assertNotIn("outcomes", public)
            paths = list((ep["task"] / "environment/public").rglob("*")) + list((ep["task"] / "environment/client").rglob("*"))
            for path in paths:
                if path.is_file():
                    self.assertNotIn("private-audit-needle-572faba0", path.read_text())
            self.assertEqual({p.name for p in (ep["task"] / "environment/client/scitmax").glob("*.py")}, {"__init__.py", "client.py", "lab_cli.py", "analysis_tools.py"})
            self.assertNotIn("private-audit-needle-572faba0", json.dumps(ep["client"].describe()))
            self.assertNotIn("private-audit-needle-572faba0", json.dumps(ep["client"].history()))

    def test_malformed_agent_fields_remain_scientific_zeros(self):
        bad_submissions = [
            [],
            {"recommendations": [None], "reasoning": "A scientific rationale"},
            {"recommendations": [{"candidate_id": 42, "evidence": [None]}], "reasoning": "A scientific rationale"},
            {"design_id": 42, "design": None, "evidence_ids": [None], "reasoning": "A scientific rationale"},
        ]
        for family in names():
            for bad in bad_submissions:
                with self.subTest(family=family, bad=bad), episode(family) as ep:
                    # Exercise genuine healthy state and legitimate finish,
                    # including invalid data that the agent could write itself.
                    finish_data(ep, bad)
                    result = grade_episode(ep)
                    self.assertEqual(result["reward"], 0, result)
                    self.assertTrue(result["checks"]["committed_artifacts_match"])

    def test_compiled_python_packages_import_without_source_repository(self):
        with episode() as ep:
            for kind, package, modules in (
                ("client", "environment/client", ["scitmax.client", "scitmax.lab_cli", "scitmax.analysis_tools"]),
                ("lab", "environment/lab/package", ["scitmax.lab"]),
                ("solution", "solution/package", ["scitmax.reference_runner", *[f"scitmax.families.{name}" for name in names()]]),
                ("verifier", "tests/package", ["scitmax.verify", *[f"scitmax.families.{name}" for name in names()]]),
            ):
                with self.subTest(package=kind):
                    env = os.environ.copy()
                    env["PYTHONPATH"] = str(ep["task"] / package)
                    result = subprocess.run([sys.executable, "-c", "import importlib; [importlib.import_module(x) for x in " + repr(modules) + "]"], cwd=ep["root"], env=env, capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_manifest_detects_mutated_package(self):
        with episode() as ep:
            client = ep["task"] / "environment/client/scitmax/client.py"
            client.write_text(client.read_text() + "\n# changed after admission\n")
            with self.assertRaisesRegex(ValueError, "Immutable package changed"):
                validate_task(ep["task"])

    @unittest.skipUnless(HAS_HARBOR, "Install the pinned Harbor validation environment")
    def test_native_harbor_models_packages_job_and_validator_cli(self):
        from harbor.models.job.config import JobConfig
        from harbor.models.task.config import TaskConfig
        from harbor.models.task.task import Task
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = [compile_task(build_spec(name, 7), root) for name in names()]
            for task in tasks:
                validate_task(task, native_harbor=True)
                config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
                self.assertEqual(config.schema_version, "1.4")
                self.assertTrue(Task.is_valid_dir(task))
            write_catalog(root, tasks, "integration")
            job_path = root / "catalogs/integration.job.yaml"
            # JSON is valid YAML; this compiler emits it to avoid a runtime YAML dependency.
            job = JobConfig.model_validate(json.loads(job_path.read_text()))
            self.assertEqual(len(job.tasks), len(names()))
            self.assertTrue(all(task.path is not None for task in job.tasks))
            result = subprocess.run([sys.executable, str(VALIDATOR_SCRIPT), str(root), "--job", str(job_path), "--cwd", str(root)], cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(len(report["tasks"]), len(names()))
            self.assertEqual(report["container_execution"], "not_performed")


if __name__ == "__main__":
    unittest.main()
