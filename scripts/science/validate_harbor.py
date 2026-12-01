#!/usr/bin/env python3
"""Validate compiled SciTMax tasks with the installed, pinned Harbor models.

This performs native schema/path/image-selection validation and a static review
of the generated private Compose topology. It does not build or run Docker.
Run with the Harbor-pinned environment documented by the project.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))


def discover_tasks(paths: list[Path]) -> list[Path]:
    """Explicit authoring-tool discovery; Harbor -p itself is not recursive."""
    found = set()
    for supplied in paths:
        path = supplied.resolve()
        if path.is_file() and path.name == "task.toml":
            found.add(path.parent)
        elif path.is_dir() and (path / "task.toml").is_file():
            found.add(path)
        elif path.is_dir():
            found.update(item.parent for item in path.rglob("task.toml"))
        else:
            raise ValueError(f"Task path does not exist: {supplied}")
    if not found:
        raise ValueError("No compiled task.toml files were found")
    return sorted(found)


def validate_agent_prerequisites(dockerfile: str) -> None:
    """Require build-time tools used by the documented offline Terminus agent.

    This checks the generated Dockerfile contract, not installed binaries. The
    native Docker probe separately runs both commands in the actual main image.
    """
    logical_lines = dockerfile.replace("\\\n", " ").splitlines()
    installs = [segment for line in logical_lines if line.lstrip().startswith("RUN ")
                for segment in line.split("&&")
                if re.search(r"\bapt-get\s+install\s", segment)]
    for package in ("tmux", "asciinema"):
        if not any(re.search(rf"(?<![\w-]){package}=[^\s;&|]+", line) for line in installs):
            raise ValueError(f"Offline Terminus-2 requires a pinned build-time {package} installation")


def validate_native_task(path: Path) -> dict:
    import yaml
    from harbor.models.task.artifacts import validate_artifact_entries
    from harbor.models.task.config import TaskConfig
    from harbor.models.task.paths import TaskPaths
    from harbor.models.task.task import Task
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
    from scitmax.compiler import validate_task

    checked = validate_task(path, native_harbor=True)
    config = TaskConfig.model_validate_toml((path / "task.toml").read_text())
    if not Task.is_valid_dir(path):
        raise ValueError(f"Harbor does not recognize this task directory: {path}")
    collisions = validate_artifact_entries(config.artifacts, convention_source="/logs/artifacts")
    if collisions:
        raise ValueError("Native Harbor artifact collision: " + collisions[0].describe())
    definition = resolve_verifier_environment_definition(config, TaskPaths(path))
    if definition is None or definition.directory != path.resolve() / "tests" or not definition.bundled_tests:
        raise ValueError("Harbor must select the dedicated tests/ verifier image")
    for name in ("ledger.json", "finalized.json"):
        exports = [artifact for artifact in config.artifacts if artifact.source == f"/state/{name}"]
        if len(exports) != 1 or exports[0].service != "lab":
            raise ValueError(f"Trusted {name} must originate only from the lab service")
    compose = yaml.safe_load((path / "environment/docker-compose.yaml").read_text())
    if set(compose.get("services", {})) != {"main", "lab"}:
        raise ValueError("The pilot Compose topology must contain exactly main and lab")
    if compose.get("networks") != {"task": {"internal": True}}:
        raise ValueError("Only a private internal task network is permitted")
    for name, service in compose["services"].items():
        if service.get("networks") != ["task"]:
            raise ValueError(f"Service {name} must attach only to the internal task network")
        for field in ("network_mode", "ports", "volumes", "volumes_from", "privileged", "cap_add", "devices", "pid", "ipc", "container_name"):
            if field in service:
                raise ValueError(f"Unexpected service privilege/network override: {name}.{field}")
    if compose["services"]["lab"].get("build", {}).get("context") != "./lab":
        raise ValueError("The lab must use its own private build context")
    ignored = (path / "environment/.dockerignore").read_text().splitlines()
    if "lab/" not in ignored:
        raise ValueError("The main image build context must exclude lab/")
    validate_agent_prerequisites((path / "environment/Dockerfile").read_text())
    for relative in ("environment/Dockerfile", "environment/lab/Dockerfile", "tests/Dockerfile"):
        first = (path / relative).read_text().splitlines()[0]
        if not re.fullmatch(r"FROM \S+@sha256:[0-9a-f]{64}", first):
            raise ValueError(f"Unpinned container base: {relative}")
    # Harbor supplies the missing main build/keepalive definition and resolves
    # relative contexts against environment/. This source file is shipped by
    # the installed framework; no Docker executable is invoked here.
    import harbor.environments.docker.docker as docker_module
    overlay_path = Path(docker_module.__file__).parent / "docker-compose-build.yaml"
    base = yaml.safe_load(overlay_path.read_text())["services"]["main"]
    if base.get("build", {}).get("context") != "${CONTEXT_DIR}" or not base.get("command"):
        raise ValueError("Installed Harbor changed the inherited main Compose contract")
    checked.update(native_task_directory=True, dedicated_verifier=True, native_artifact_collisions=0,
                   compose_static_review=True, default_agent_terminal_tools_declared=True)
    return checked


def validate_native_job(path: Path, launch_cwd: Path) -> dict:
    import yaml
    from harbor.models.job.config import JobConfig
    from harbor.models.task.task import Task

    config = JobConfig.model_validate(yaml.safe_load(path.read_text()))
    if not config.tasks or config.datasets:
        raise ValueError("Generated pilot jobs must enumerate explicit task leaves")
    for task in config.tasks:
        if task.path is None:
            raise ValueError("Generated local catalog contains a nonlocal task")
        resolved = task.path if task.path.is_absolute() else launch_cwd / task.path
        if not Task.is_valid_dir(resolved):
            raise ValueError(f"Job task is not a valid leaf from --cwd: {task.path}")
    return {"job": str(path), "tasks": len(config.tasks), "n_attempts": config.n_attempts, "n_concurrent_trials": config.n_concurrent_trials}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Task leaves, task.toml files, or generated corpus roots")
    parser.add_argument("--job", action="append", type=Path, default=[], help="Native job YAML/JSON; repeat for multiple jobs")
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="The intended Harbor launch working directory for relative job task paths")
    args = parser.parse_args(argv)
    try:
        import harbor
        tasks = [validate_native_task(path) for path in discover_tasks(args.paths)]
        jobs = [validate_native_job(path.resolve(), args.cwd.resolve()) for path in args.job]
        print(json.dumps({"harbor_version": harbor.__version__, "tasks": tasks, "jobs": jobs, "container_execution": "not_performed"}, indent=2))
        return 0
    except ImportError as exc:
        print(f"Install the project's pinned Harbor environment before native validation: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"Harbor validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
