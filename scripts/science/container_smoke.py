#!/usr/bin/env python3
"""Docker-only acceptance through native Harbor Jobs, never a host fallback.

Runs oracle and nop on all five compiled families, then a fixed diagnostic Harbor
agent to check the main/lab isolation boundary. This script requires a working
Linux Docker daemon and Compose plugin. Component tests do not replace this run.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scitmax.io import read_json, write_json


class DockerUnavailable(RuntimeError):
    pass


ISOLATION_CHECKS = {
    "lab_reachable", "public_api_has_no_private_outcomes",
    "private_assets_and_host_socket_absent", "representative_external_tcp_denied",
    "no_http_admin_freeze", "default_agent_terminal_tools_available",
}


def require_docker() -> dict:
    """Fail explicitly instead of replacing a container trial with local code."""
    executable = shutil.which("docker")
    if executable is None:
        raise DockerUnavailable("Docker is not installed; native container acceptance was not executed. There is no host fallback.")
    try:
        info = subprocess.run([executable, "info", "--format", "{{json .}}"], capture_output=True, text=True, timeout=20)
        if info.returncode != 0:
            raise DockerUnavailable("The Docker daemon is unavailable; native acceptance was not executed. " + info.stderr.strip()[:500])
        parsed = json.loads(info.stdout)
        if parsed.get("OSType") != "linux":
            raise DockerUnavailable("The scientific container profile requires a Linux Docker daemon.")
        compose = subprocess.run([executable, "compose", "version", "--short"], capture_output=True, text=True, timeout=20)
        if compose.returncode != 0:
            raise DockerUnavailable("The Docker Compose plugin is unavailable; native acceptance was not executed.")
        return {"engine_version": parsed.get("ServerVersion"), "compose_version": compose.stdout.strip(), "os_type": "linux"}
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise DockerUnavailable(f"Docker preflight failed; no scientific task was executed: {exc}") from exc


# This is a fixed diagnostic command executed by a native Harbor agent in main.
# It is not an agent-written verifier, custom environment, or scientific solver.
ISOLATION_PROBE = r'''
import json
from pathlib import Path
import shutil
import socket
import subprocess
import urllib.error
import urllib.request

checks = {}
checks["default_agent_terminal_tools_available"] = all(
    shutil.which(command) is not None
    and subprocess.run([command, flag], capture_output=True, timeout=3).returncode == 0
    for command, flag in (("tmux", "-V"), ("asciinema", "--version"))
)
with urllib.request.urlopen("http://lab:8000/health", timeout=3) as response:
    health = json.load(response)
checks["lab_reachable"] = health.get("ok") is True and health.get("data", {}).get("status") == "healthy"
with urllib.request.urlopen("http://lab:8000/describe", timeout=3) as response:
    description = json.load(response)
checks["public_api_has_no_private_outcomes"] = all(key not in description.get("data", {}) for key in ("private", "outcomes", "seed"))
private_paths = ("/opt/private/spec.json", "/tests/private/spec.json", "/state/state.sqlite3", "/state/ledger.json", "/solution/solve.sh", "/var/run/docker.sock", "/run/docker.sock")
checks["private_assets_and_host_socket_absent"] = all(not Path(path).exists() for path in private_paths)
denied = []
for address in ("1.1.1.1", "8.8.8.8"):
    try:
        with socket.create_connection((address, 443), timeout=2):
            denied.append(False)
    except OSError:
        denied.append(True)
checks["representative_external_tcp_denied"] = all(denied)
request = urllib.request.Request("http://lab:8000/freeze", data=b"{}", method="POST", headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request, timeout=3):
        checks["no_http_admin_freeze"] = False
except urllib.error.HTTPError as error:
    checks["no_http_admin_freeze"] = 400 <= error.code < 500
print(json.dumps(checks, sort_keys=True))
'''


try:
    from harbor.agents.base import BaseAgent
except ImportError:
    BaseAgent = None


if BaseAgent is not None:
    class IsolationProbeAgent(BaseAgent):
        """A diagnostic native Harbor agent, with no model or API credentials."""

        @staticmethod
        def name() -> str:
            return "scitmax-isolation-probe"

        def version(self) -> str:
            return "1.0.0"

        async def setup(self, environment) -> None:
            return None

        async def run(self, instruction, environment, context) -> None:
            context.metadata = {"isolation_probe": {}, "probe_completed": False}
            result = await environment.exec("python -c " + shlex.quote(ISOLATION_PROBE), timeout_sec=20)
            if result.return_code != 0:
                raise RuntimeError("The container isolation probe failed to execute: " + (result.stderr or "")[:500])
            checks = json.loads(result.stdout or "")
            if not isinstance(checks, dict) or not checks or any(type(value) is not bool for value in checks.values()):
                raise RuntimeError("The container probe returned invalid diagnostics")
            context.metadata = {"isolation_probe": checks, "probe_completed": True}
            write_json(self.logs_dir / "isolation_probe.json", checks)
            if not all(checks.values()):
                raise RuntimeError("Container isolation checks failed")


def summarize_probe_results(results: list, expected_paths: set[str]) -> dict:
    """Require exactly one successful diagnostic trial on every concrete task."""
    from scitmax.training import binary_reward
    rows = []
    seen = set()
    for result in results:
        path = str(result.config.task.path.resolve()) if result.config.task.path else ""
        metadata = result.agent_result.metadata if result.agent_result is not None else {}
        metadata = metadata or {}
        checks = metadata.get("isolation_probe", {})
        try:
            reward_ok = binary_reward(result) == 0
        except (ValueError, RuntimeError):
            reward_ok = False
        accepted = (
            path in expected_paths and path not in seen
            and result.agent_info.name == "scitmax-isolation-probe"
            and result.exception_info is None and reward_ok
            and metadata.get("probe_completed") is True
            and isinstance(checks, dict) and set(checks) == ISOLATION_CHECKS
            and all(type(value) is bool and value for value in checks.values())
        )
        rows.append({"task_path": path, "trial_id": str(result.id), "accepted": bool(accepted), "checks": checks})
        seen.add(path)
    return {"accepted": len(rows) == len(expected_paths) and seen == expected_paths and all(row["accepted"] for row in rows), "trials": rows}


async def run_container_acceptance(config_path: Path, task_root: Path, output: Path, *, repeats=1, concurrency=1) -> dict:
    from scitmax.admission import admit_catalog, execute_config, load_job_config
    from scitmax.families import FAMILIES

    config = load_job_config(config_path, task_root=task_root)
    expected = {str(task.path.resolve()) for task in config.tasks}
    families = {read_json(task.path / "authoring/instance.json")["family_id"] for task in config.tasks}
    if families != set(FAMILIES.values()):
        raise ValueError("Container smoke acceptance requires a catalog covering all five implemented families")
    admission = await admit_catalog(config_path, output / "admission", repeats=repeats,
                                    task_root=task_root, n_concurrent_trials=concurrency)
    probe_name = "science-isolation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    probe_config = load_job_config(config_path, task_root=task_root, overrides={
        "job_name": probe_name, "jobs_dir": str(output / "isolation-jobs"),
        "n_attempts": 1, "n_concurrent_trials": concurrency,
        "agents": [{"import_path": "scripts.science.container_smoke:IsolationProbeAgent"}],
        "retry": {"max_retries": 0},
    })
    write_json(output / "isolation.job.json", probe_config.model_dump(mode="json"))
    job, native_result = await execute_config(probe_config)
    isolation = summarize_probe_results(native_result.trial_results, expected)
    isolation["job_dir"] = str(job.job_dir)
    return {
        "schema_version": "scitmax.container_acceptance.v1",
        "status": "passed" if admission["accepted"] and isolation["accepted"] else "failed",
        "container_execution": "native_harbor_docker",
        "accepted": bool(admission["accepted"] and isolation["accepted"]),
        "oracle_nop": admission, "isolation": isolation,
        "scope": "All five family tasks, binary oracle/nop and fixed in-container isolation probes; no prospective scientific validation is implied.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, help="Root for generated relative task references; defaults to config.parent.parent")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--concurrency", type=int, default=1, choices=(1, 2))
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": "scitmax.container_acceptance.v1", "accepted": False, "status": "blocked", "container_execution": "not_performed"}
    try:
        docker = require_docker()
        config = args.config.resolve()
        root = args.root.resolve() if args.root else config.parent.parent
        report = asyncio.run(run_container_acceptance(config, root, output, repeats=args.repeats, concurrency=args.concurrency))
        report["docker"] = docker
        code = 0 if report["accepted"] else 1
    except DockerUnavailable as exc:
        report["reason"] = str(exc)
        code = 2
    except Exception as exc:
        report.update(status="failed", reason=f"{type(exc).__name__}: {exc}", container_execution="attempt_failed_or_incomplete")
        code = 1
    write_json(output / "smoke-report.json", report)
    print(json.dumps(report, indent=2, default=str))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
