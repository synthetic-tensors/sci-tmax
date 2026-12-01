"""Native Harbor job execution and oracle/no-op admission.

These helpers orchestrate Harbor Jobs. They do not execute tasks in a second
sandbox, reimplement the verifier, or substitute component tests for admission.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from .io import read_json, write_json


def _harbor_job_model():
    try:
        from harbor.models.job.config import JobConfig
    except ImportError as exc:
        raise RuntimeError("Install the pinned Harbor dependency before running or admitting Harbor tasks.") from exc
    return JobConfig


def load_job_config(config_path: str | Path | dict, *, task_root: str | Path | None = None,
                    overrides: dict | None = None, validate_tasks: bool = True):
    """Load a generated catalog/job and resolve its local paths before Harbor.

    Generated catalogs/NAME files use their parent project directory as the
    root. Other job files retain Harbor's launch-CWD convention unless task_root
    is explicit. Paths become absolute in the validated JobConfig.
    """
    source = None
    if isinstance(config_path, dict):
        data = deepcopy(config_path)
    else:
        source = Path(config_path).expanduser().resolve()
        text = source.read_text()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError("PyYAML (installed with Harbor) is required for YAML job files.") from exc
            data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("Expected a native Harbor job or a SciTMax catalog")
    root = Path(task_root).expanduser().resolve() if task_root is not None else (
        source.parent.parent if source is not None and source.parent.name == "catalogs" else Path.cwd().resolve()
    )
    if data.get("schema_version") == "scitmax.catalog.v1":
        data = {"schema_version": 1, "job_name": source.stem if source else "science",
                "jobs_dir": str(root / "jobs"), "n_attempts": 1, "n_concurrent_trials": 4,
                "environment": {"type": "docker"}, "agents": [{"name": "oracle"}],
                "tasks": [{"path": entry["path"]} for entry in data["tasks"]]}
    if overrides:
        data.update(deepcopy(overrides))
    if not data.get("tasks") or data.get("datasets") or data.get("source_jobs"):
        raise ValueError("SciTMax execution requires an explicit nonempty list of compiled local task leaves")
    if data.get("install_only") or data.get("verifier", {}).get("disable"):
        raise ValueError("Scientific execution requires the task verifier to run")
    if data.get("artifacts"):
        raise ValueError("Run-level artifact overrides are disabled to preserve trusted service paths")
    tasks = []
    seen = set()
    for entry in data["tasks"]:
        if not isinstance(entry, dict) or not entry.get("path") or entry.get("git_url") or entry.get("name"):
            raise ValueError("Only explicit compiled local task paths are supported")
        path = Path(entry["path"]).expanduser()
        path = (root / path).resolve() if not path.is_absolute() else path.resolve()
        if path in seen:
            raise ValueError("Duplicate task path; use n_attempts for repeated trials")
        seen.add(path)
        if validate_tasks:
            from .compiler import validate_task
            validate_task(path, native_harbor=True)
        tasks.append({**entry, "path": str(path)})
    data["tasks"] = tasks
    jobs_dir = Path(data.get("jobs_dir", "jobs")).expanduser()
    data["jobs_dir"] = str((root / jobs_dir).resolve() if not jobs_dir.is_absolute() else jobs_dir.resolve())
    return _harbor_job_model().model_validate(data)


async def execute_config(config):
    """Use the supported asynchronous Harbor Job factory and lifecycle."""
    from harbor.job import Job
    job = await Job.create(config)
    result = await job.run()
    return job, result


async def run_job(config_path: str | Path | dict, *, overrides: dict | None = None,
                  task_root: str | Path | None = None) -> dict:
    config = load_job_config(config_path, task_root=task_root, overrides=overrides)
    job, result = await execute_config(config)
    return {"job_dir": str(job.job_dir), "job_id": str(result.id),
            "result": result.model_dump(mode="json", exclude={"trial_results"}),
            "trial_count": len(result.trial_results)}


def summarize_admission(trial_results: list, expected_tasks: dict[str, dict], repeats: int) -> dict:
    """A native-valid oracle 1 and nop 0 are required on every repetition."""
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    from .training import binary_reward, native_trial_result, RolloutValidationError
    counts = {identity: {"oracle": [], "nop": [], "invalid": [], "unexpected_agents": []}
              for identity in expected_tasks}
    unexpected = []
    seen_trials = set()
    for raw in trial_results:
        try:
            result = native_trial_result(raw)
            if str(result.id) in seen_trials:
                raise RolloutValidationError("duplicate_trial", "Repeated result IDs are not independent admission attempts")
            seen_trials.add(str(result.id))
            path = str(result.config.task.path.resolve()) if result.config.task.path else ""
            task_name = Path(path).name
            match = next((key for key, meta in expected_tasks.items()
                          if str(Path(meta["path"]).resolve()) == path), None)
            if match is None:
                unexpected.append({"trial_id": str(result.id), "reason": "unknown_task", "task_name": task_name})
                continue
            agent = result.agent_info.name
            if agent not in ("oracle", "nop"):
                counts[match]["unexpected_agents"].append(agent)
                continue
            reward = binary_reward(result)
            counts[match][agent].append(reward)
        except RolloutValidationError as exc:
            try:
                result_id = str(raw.id) if hasattr(raw, "id") else str(raw.get("id", "unknown"))
                raw_path = str(raw.config.task.path.resolve()) if hasattr(raw, "config") else str(Path(raw.get("config", {}).get("task", {}).get("path", "")).resolve())
                match = next((key for key, meta in expected_tasks.items() if str(Path(meta["path"]).resolve()) == raw_path), None)
            except (AttributeError, TypeError, ValueError):
                result_id, match = "unknown", None
            issue = {"trial_id": result_id, "reason": exc.code}
            if match is None:
                unexpected.append(issue)
            else:
                counts[match]["invalid"].append(issue)
    rows = []
    for identity, values in counts.items():
        accepted = (len(values["oracle"]) == repeats and all(x == 1 for x in values["oracle"])
                    and len(values["nop"]) == repeats and all(x == 0 for x in values["nop"])
                    and not values["invalid"] and not values["unexpected_agents"])
        rows.append({"instance_id": identity, "family_id": expected_tasks[identity]["family_id"],
                     "accepted": accepted, "expected_repetitions_per_agent": repeats, **values})
    return {"schema_version": "scitmax.harbor_admission.v1",
            "accepted": bool(rows) and all(row["accepted"] for row in rows) and not unexpected,
            "tasks": rows, "unexpected_results": unexpected,
            "scope": "Native Harbor oracle/no-op execution; scientific negative, leakage and domain-expert gates remain separately reported."}


async def admit_catalog(config_path: str | Path | dict, output_dir: str | Path, *, repeats: int = 5,
                        task_root: str | Path | None = None, prepare_only: bool = False,
                        n_concurrent_trials: int = 4) -> dict:
    """Prepare or execute the exact compiled tasks with native oracle and nop."""
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    output_dir = Path(output_dir).expanduser().resolve()
    run_name = "science-admission-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    config = load_job_config(config_path, task_root=task_root, overrides={
        "job_name": run_name, "jobs_dir": str(output_dir / "jobs"), "n_attempts": repeats,
        "n_concurrent_trials": n_concurrent_trials, "agents": [{"name": "oracle"}, {"name": "nop"}],
        "retry": {"max_retries": 0},
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    config_file = output_dir / f"{run_name}.job.json"
    write_json(config_file, config.model_dump(mode="json"))
    expected = {}
    for task in config.tasks:
        manifest = read_json(task.path / "authoring/instance.json")
        expected[manifest["instance_id"]] = {"path": str(task.path), "family_id": manifest["family_id"]}
    if prepare_only:
        return {"status": "prepared_not_executed", "job_config": str(config_file),
                "tasks": len(expected), "planned_trials": len(expected) * repeats * 2,
                "accepted": False, "execution_required": True}
    job, result = await execute_config(config)
    report = summarize_admission(result.trial_results, expected, repeats)
    report.update(job_dir=str(job.job_dir), job_id=str(result.id), job_config=str(config_file),
                  native_stats=result.stats.model_dump(mode="json"))
    report_path = output_dir / f"{run_name}.report.json"
    write_json(report_path, report)
    return {**report, "report_path": str(report_path)}
