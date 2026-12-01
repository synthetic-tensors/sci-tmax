"""Check the Docker acceptance gate without pretending to run containers."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.science import container_smoke
from scripts.science.validate_harbor import validate_agent_prerequisites


class DockerGateTests(unittest.TestCase):
    def test_missing_docker_fails_without_host_fallback(self):
        with patch.object(container_smoke.shutil, "which", return_value=None):
            with self.assertRaisesRegex(container_smoke.DockerUnavailable, "no host fallback"):
                container_smoke.require_docker()

    def test_daemon_failure_is_not_a_scientific_failure(self):
        failure = SimpleNamespace(returncode=1, stdout="", stderr="Cannot connect to Docker daemon")
        with patch.object(container_smoke.shutil, "which", return_value="/usr/bin/docker"), patch.object(container_smoke.subprocess, "run", return_value=failure):
            with self.assertRaisesRegex(container_smoke.DockerUnavailable, "daemon is unavailable"):
                container_smoke.require_docker()

    def test_cli_records_blocked_not_passed_when_docker_is_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(container_smoke, "require_docker", side_effect=container_smoke.DockerUnavailable("not available")), patch.object(container_smoke, "run_container_acceptance") as execute, contextlib.redirect_stdout(io.StringIO()):
                code = container_smoke.main(["--config", "unused.yaml", "--output", str(output)])
            self.assertEqual(code, 2)
            execute.assert_not_called()
            report = json.loads((output / "smoke-report.json").read_text())
            self.assertFalse(report["accepted"])
            self.assertEqual(report["container_execution"], "not_performed")

    def test_probe_source_is_fixed_and_has_no_scientific_solver(self):
        compile(container_smoke.ISOLATION_PROBE, "container_isolation_probe", "exec")
        self.assertIn("http://lab:8000/health", container_smoke.ISOLATION_PROBE)
        self.assertIn("/opt/private/spec.json", container_smoke.ISOLATION_PROBE)
        self.assertNotIn("scitmax.reference_runner", container_smoke.ISOLATION_PROBE)

    def test_offline_default_agent_tools_must_be_installed_at_build_time(self):
        validate_agent_prerequisites("RUN apt-get update && apt-get install -y tmux=3.3a-3 asciinema=2.2.0-1\n")
        for absent in (
            "RUN pip install numpy\n",
            "# RUN apt-get install tmux=3.3a-3 asciinema=2.2.0-1\n",
            "RUN apt-get install -y tmux asciinema\n",
            "RUN apt-get install -y tmux=3.3a-3\n",
        ):
            with self.subTest(dockerfile=absent), self.assertRaisesRegex(ValueError, "Offline Terminus-2"):
                validate_agent_prerequisites(absent)

    @unittest.skipUnless(importlib.util.find_spec("harbor") is not None, "Requires pinned Harbor")
    def test_native_agent_import_path_resolves(self):
        from harbor.agents.factory import AgentFactory
        from harbor.models.trial.config import AgentConfig
        resolved = AgentFactory.get_agent_class_from_config(AgentConfig(import_path="scripts.science.container_smoke:IsolationProbeAgent"))
        self.assertEqual(resolved.name(), "scitmax-isolation-probe")
        with tempfile.TemporaryDirectory() as directory:
            agent = resolved(logs_dir=Path(directory))
            self.assertEqual(agent.version(), "1.0.0")

    def test_missing_isolation_predicate_cannot_pass(self):
        path = Path("/task/example")
        result = SimpleNamespace(
            config=SimpleNamespace(task=SimpleNamespace(path=path)),
            agent_result=SimpleNamespace(metadata={"probe_completed": True, "isolation_probe": {"lab_reachable": True}}),
            agent_info=SimpleNamespace(name="scitmax-isolation-probe"),
            exception_info=None, id="trial-example",
        )
        with patch("scitmax.training.binary_reward", return_value=0):
            report = container_smoke.summarize_probe_results([result], {str(path)})
        self.assertFalse(report["accepted"])


if __name__ == "__main__":
    unittest.main()
