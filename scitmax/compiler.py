"""Deterministic family -> concrete Harbor task compiler (no custom executor)."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import tomllib
from . import HARBOR_REVISION, TMAX_REVISION, TBSCIENCE_REVISION, __version__
from .contracts import public_view, validate_instance
from .families import FAMILIES, get_family
from .io import digest, file_sha256, read_json, write_json

BASE_IMAGE = "python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e"
PACKAGE = Path(__file__).resolve().parent
OUTPUT_PATHS = ["/app/output/submission.json", "/app/output/report.md"]


def _text(path, text, executable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(0o755)


def _copy_runtime(destination, kind):
    destination = Path(destination) / "scitmax"
    destination.mkdir(parents=True, exist_ok=True)
    if kind == "client":
        files = ["client.py", "lab_cli.py", "analysis_tools.py"]
        _text(destination / "__init__.py", '"""Budgeted scientific lab client."""\n')
    elif kind == "lab":
        files = ["__init__.py", "lab.py"]
    elif kind == "solution":
        files = ["__init__.py", "client.py", "reference_runner.py"]
    else:
        files = ["__init__.py", "io.py", "verify.py"]
    for name in files:
        shutil.copy2(PACKAGE / name, destination / name)
    if kind in ("solution", "verifier"):
        shutil.copytree(PACKAGE / "families", destination / "families",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def _instruction(public):
    steps = "\n".join(f"- {x}" for x in public.get("instructions", []))
    requirements = "\n".join(f"- {x}" for x in public.get("submission_requirements", []))
    example = json.dumps(public.get("submission_example", {}), indent=2)
    success = json.dumps(public["success"], indent=2)
    lab = public["lab"]
    return f"""# {public.get('title', public['family_id'])}

{public['objective']}

## Evidence and resources

This task uses **{public['evidence_mode']}**. Its scientific interpretation and
source provenance are in `/app/data/task.json`. Simulated results are not
experimental measurements. No external network or unlisted measurements are
available. Python, its standard library and pinned NumPy are installed; all
required input data and features are already in `/app/data/`. Public numerical
helpers in `scitmax.analysis_tools` provide feature matrices, regularized linear
fits and aligned-sequence Hamming distances. Their model standard errors are
conditional on the fitted model, not calibrated biological confidence intervals.

Read `/app/data/task.json`, `/app/data/candidates.json`, and
`/app/data/initial_observations.json`. The public task contract defines the
endpoint units, contexts, available features and acceptance requirements.

{steps}

You have {lab['budget']} experimental credits, at most {lab['max_rounds']} accepted
batches and at most {lab['max_batch_size']} experiments per batch. Predictions
must be committed before results. Every newly accepted batch consumes one round.
Retrying an identical idempotency key does not consume another round. Repeating
an acquired record provides no new evidence. Unexecuted accepted batches retain
their reserved cost and remain incomplete.

## Laboratory interface

Run `science-lab --help` for exact command syntax. The lab is available at
`http://lab:8000`. It exposes only the published action catalogue, your budget,
your observations and final commitment. Missing source measurements are
unavailable; do not impute them as successful experiments.

For Python, use `from scitmax.client import LabClient` and
`lab = LabClient("http://lab:8000")`. Request a batch with:

```python
observations = lab.observe(
    [{{"candidate_id": "ID_FROM_CATALOG", "assay_id": "ASSAY_FROM_CATALOG",
       "prediction": {{"mean": 0.0}}}}],
    hypothesis="A concise scientific prediction informed by the current evidence.",
    idempotency_key="round-1",
)
```

Use a meaningful forecast in place of the illustrative zero. `lab.describe()`,
`lab.budget()` and `lab.history()` return the allowed catalogue and episode state.
Do not rely on undeclared conditions, invented replicates or unobserved outcomes.

## Required scientific outputs

{requirements}

Write a JSON object to `/app/output/submission.json` using this schema:

```json
{example}
```

Write a concise evidence-linked scientific account to `/app/output/report.md`,
including your method, relevant observations and limitations. A rationale does
not replace the required scientific result.

The public success conditions are:

```json
{success}
```

After writing both files, commit their SHA-256 hashes with `lab.finish(hashes)`,
where the keys are the exact absolute paths above. For example:

```python
import hashlib
from pathlib import Path
paths = ["/app/output/submission.json", "/app/output/report.md"]
lab.finish({{p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}})
```

Final commitment closes acquisition. Do not change the files afterward.
You have 600 seconds to complete this task.
"""


def _task_toml(spec):
    slug = spec["instance_id"]
    title = json.dumps(spec["public"].get("title", spec["family_id"]))
    return f"""schema_version = "1.4"
artifacts = [
  {{ source = "/app/output/submission.json" }},
  {{ source = "/app/output/report.md" }},
  {{ source = "/state/ledger.json", service = "lab" }},
  {{ source = "/state/finalized.json", service = "lab" }},
]

[task]
name = "scitmax/{slug}"
description = {title}
keywords = ["science", "experimental-design", "binary-reward"]

[metadata]
domain = "{spec['domain']}"
field = "{spec['field']}"
family_id = "{spec['family_id']}"
family_version = "{spec['family_version']}"
evidence_mode = "{spec['evidence_mode']}"
instance_id = "{slug}"
tags = ["scitmax", "{spec['evidence_mode']}", "binary-reward"]

[agent]
timeout_sec = 600.0

[environment]
network_mode = "no-network"
build_timeout_sec = 600.0
cpus = 2
memory_mb = 4096
storage_mb = 10240
gpus = 0
workdir = "/app"

[verifier]
timeout_sec = 120.0
environment_mode = "separate"

[[verifier.collect]]
service = "lab"
command = "python -m scitmax.lab freeze --state-dir /state"
timeout_sec = 15.0

[verifier.environment]
network_mode = "no-network"
build_timeout_sec = 600.0
cpus = 2
memory_mb = 4096
storage_mb = 10240
gpus = 0
workdir = "/app"
"""


def check_exposure(spec, split):
    provenance = spec.get("provenance", {})
    identity = " ".join(str(provenance.get(k, "")) for k in
                        ("source_id", "campaign_id", "source_campaign_id", "source_url")).lower()
    if split == "train" and any(x in identity for x in ("amy_bacsu", "/amylase/", "flip2_amylase")):
        raise ValueError("AMY_BACSU is reserved for independent benchmark evaluation; training rejected")


def build_spec(family, seed, pack=None, difficulty="standard", split="train"):
    module = get_family(family)
    spec = module.build_instance(seed=seed, pack=pack, difficulty=difficulty)
    spec.setdefault("schema_version", "scitmax.instance.v1")
    spec.setdefault("family_version", "1.0.0")
    spec.setdefault("domain", module.DOMAIN)
    spec.setdefault("field", module.FIELD)
    spec["family_id"] = module.FAMILY_ID
    spec["seed"] = seed
    spec["difficulty"] = difficulty
    spec["split"] = split
    spec["compiler_version"] = __version__
    spec["implementation_sha256"] = digest({
        str(p.relative_to(PACKAGE)): file_sha256(p)
        for p in sorted(PACKAGE.rglob("*")) if p.is_file()
        and "__pycache__" not in p.parts
        and (p.suffix == ".py" or p.parent == PACKAGE / "resources")
    })
    spec["lab"].setdefault("max_requests", 128)
    spec["lab"].setdefault("deadline_seconds", 600)
    spec["lab"].setdefault("repeat_policy", "same_record_no_new_information")
    spec.pop("instance_id", None)
    spec["scientific_sha256"] = digest({k: spec[k] for k in
        ("family_id", "family_version", "public", "private", "lab", "evidence_mode")})
    identifier = digest(spec)
    short = next(k for k, v in FAMILIES.items() if v == spec["family_id"])
    spec["instance_id"] = f"{short}-{difficulty}-{identifier[:12]}"
    check_exposure(spec, split)
    validate_instance(spec)
    return spec


def compile_task(spec, root, base_image=BASE_IMAGE):
    root = Path(root)
    destination = root / "tasks" / spec["domain"] / spec["field"] / spec["instance_id"]
    expected_hash = digest(spec)
    if destination.exists():
        manifest = read_json(destination / "authoring/instance.json")
        if manifest.get("spec_sha256") != expected_hash or manifest.get("base_image") != base_image:
            raise ValueError("Refusing to overwrite a different immutable task")
        validate_task(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".compile-", dir=destination.parent))
    try:
        public = public_view(spec)
        write_json(staging / "environment/public/task.json", public)
        write_json(staging / "environment/public/candidates.json", public["candidates"])
        write_json(staging / "environment/public/initial_observations.json", public.get("initial_observations", []))
        _copy_runtime(staging / "environment/client", "client")
        _copy_runtime(staging / "environment/lab/package", "lab")
        _copy_runtime(staging / "solution/package", "solution")
        _copy_runtime(staging / "tests/package", "verifier")
        shutil.copy2(PACKAGE / "resources/agent-requirements.txt",
                     staging / "environment/agent-requirements.txt")
        write_json(staging / "environment/lab/private/spec.json", spec)
        write_json(staging / "tests/private/spec.json", spec)
        _text(staging / "task.toml", _task_toml(spec))
        _text(staging / "instruction.md", _instruction(public))
        _text(staging / "environment/Dockerfile", f"""FROM {base_image}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/science-client OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN apt-get update \\
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tmux=3.3a-3 asciinema=2.2.0-1 \\
    && dpkg-query -W > /opt/science-system-packages.txt \\
    && rm -rf /var/lib/apt/lists/*
COPY agent-requirements.txt /tmp/agent-requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/agent-requirements.txt
COPY client/ /opt/science-client/
COPY public/ /app/data/
COPY science-lab /usr/local/bin/science-lab
RUN chmod 755 /usr/local/bin/science-lab && mkdir -p /app/output
CMD ["sleep", "infinity"]
""")
        _text(staging / "environment/science-lab", '#!/bin/sh\nexec python -m scitmax.lab_cli "$@"\n', True)
        _text(staging / "environment/.dockerignore", "lab/\n__pycache__/\n*.pyc\n")
        _text(staging / "environment/lab/Dockerfile", f"""FROM {base_image}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/science
WORKDIR /app
COPY package/ /opt/science/
COPY private/spec.json /opt/private/spec.json
RUN mkdir -p /state
CMD ["python", "-m", "scitmax.lab", "serve", "--spec", "/opt/private/spec.json", "--state-dir", "/state", "--host", "0.0.0.0", "--port", "8000"]
""")
        _text(staging / "environment/docker-compose.yaml", """services:
  main:
    depends_on:
      lab:
        condition: service_healthy
    networks: [task]
  lab:
    build:
      context: ./lab
      dockerfile: Dockerfile
    expose: ["8000"]
    networks: [task]
    cpus: 0.5
    mem_limit: 512m
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read()"]
      interval: 2s
      timeout: 3s
      retries: 20
networks:
  task:
    internal: true
""")
        _text(staging / "solution/solve.sh", """#!/bin/bash
set -euo pipefail
export PYTHONPATH=/solution/package
exec python -m scitmax.reference_runner
""", True)
        _text(staging / "tests/Dockerfile", f"""FROM {base_image}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/tests/package
WORKDIR /app
COPY . /tests/
RUN chmod 755 /tests/test.sh
""")
        _text(staging / "tests/test.sh", """#!/bin/bash
set -euo pipefail
exec python -m scitmax.verify
""", True)
        manifest = {
            "schema_version": "scitmax.manifest.v1",
            "instance_id": spec["instance_id"],
            "family_id": spec["family_id"], "family_version": spec["family_version"],
            "seed": spec["seed"], "difficulty": spec["difficulty"], "split": spec["split"],
            "evidence_mode": spec["evidence_mode"],
            "spec_sha256": expected_hash, "public_sha256": digest(public),
            "scientific_sha256": spec["scientific_sha256"],
            "provenance": spec["provenance"], "base_image": base_image,
            "upstream": {"tmax": TMAX_REVISION, "harbor": HARBOR_REVISION,
                         "terminal_bench_science_structure": TBSCIENCE_REVISION},
            "review_status": "engineering-tested; domain-expert review required before research claims",
            "generalization_track": ("within_family_simulation_new_seed" if spec["evidence_mode"] == "simulation"
                                      else "within_campaign_replay"),
        }
        write_json(staging / "authoring/instance.json", manifest)
        _text(staging / "README.md", f"""# {public.get('title', spec['family_id'])}

Family: {spec['family_id']} {spec['family_version']}. Evidence: {spec['evidence_mode']}.

## Difficulty

{spec['difficulty']} tier. The task requires budgeted scientific observations,
evidence-backed decisions and a binary scientific acceptance contract.

## Reference solution

The reference uses public inputs and the same lab interface and budgets.
It receives no private outcome table. See the authoring record for provenance.

## Verification

Harbor collects the committed submission and a service-origin sealed ledger.
A separate no-network verifier checks integrity and the scientific predicates.
It writes exactly 0 or 1; continuous diagnostics are stored in metrics.json.
""")
        _text(staging / "authoring/README.md", f"""# Reproduction and provenance

This task was generated by SciTMax {__version__}. See instance.json for immutable
identity, source provenance, split, image pin and review status.

Run from this corpus root:

    harbor run -p tasks/{spec['domain']}/{spec['field']}/{spec['instance_id']} -a oracle -e docker
    harbor run -p tasks/{spec['domain']}/{spec['field']}/{spec['instance_id']} -a nop -e docker

This is an independently generated training task, not an upstream
Terminal-Bench-Science benchmark fixture. Private task assets may be distributed
only according to the source rights. Keep them inaccessible to the policy.
""")
        _text(staging / "NOTICE", json.dumps(spec["provenance"], indent=2) + "\n")
        manifest["files"] = {
            str(p.relative_to(staging)): file_sha256(p)
            for p in sorted(staging.rglob("*")) if p.is_file()
            and p.relative_to(staging).as_posix() != "authoring/instance.json"
        }
        write_json(staging / "authoring/instance.json", manifest)
        validate_task(staging)
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def validate_task(task, native_harbor=False):
    task = Path(task)
    required = ("instruction.md", "task.toml", "environment/Dockerfile",
                "environment/docker-compose.yaml", "solution/solve.sh",
                "tests/Dockerfile", "tests/test.sh", "authoring/instance.json")
    if any(not (task / p).is_file() for p in required):
        raise ValueError("Incomplete Harbor task package")
    cfg = tomllib.loads((task / "task.toml").read_text())
    if cfg["verifier"]["environment_mode"] != "separate":
        raise ValueError("Scientific tasks require separate verification")
    if cfg["verifier"]["environment"]["network_mode"] != "no-network":
        raise ValueError("Verifier must not have network access")
    claimed = [x["source"] for x in cfg["artifacts"]] + ["/logs/artifacts"]
    for i, x in enumerate(claimed):
        for y in claimed[i + 1:]:
            if x == y or x.startswith(y.rstrip("/") + "/") or y.startswith(x.rstrip("/") + "/"):
                raise ValueError("Artifact path overlap")
    ledger_entry = next(x for x in cfg["artifacts"] if x["source"] == "/state/ledger.json")
    if ledger_entry.get("service") != "lab":
        raise ValueError("Ledger must originate from lab service")
    spec = read_json(task / "tests/private/spec.json")
    validate_instance(spec)
    if file_sha256(task / "tests/private/spec.json") != file_sha256(task / "environment/lab/private/spec.json"):
        raise ValueError("Lab/verifier scientific spec mismatch")
    public = read_json(task / "environment/public/task.json")
    if public != public_view(spec):
        raise ValueError("Public contract mismatch")
    client_files = {p.name for p in (task / "environment/client/scitmax").glob("*.py")}
    if client_files != {"__init__.py", "client.py", "lab_cli.py", "analysis_tools.py"}:
        raise ValueError("Unexpected private/runtime files in agent client package")
    dockerfile = (task / "environment/Dockerfile").read_text()
    if "COPY ." in dockerfile or "COPY lab" in dockerfile:
        raise ValueError("Agent build must copy allowlisted public assets only")
    spec_manifest = read_json(task / "authoring/instance.json")
    for relative, expected in spec_manifest.get("files", {}).items():
        if file_sha256(task / relative) != expected:
            raise ValueError(f"Immutable package changed: {relative}")
    if native_harbor:
        from harbor.models.task.config import TaskConfig
        TaskConfig.model_validate_toml((task / "task.toml").read_text())
    return {"task": str(task), "instance_id": spec["instance_id"], "valid": True,
            "native_harbor_schema": native_harbor}


def write_catalog(root, tasks, name="science"):
    root = Path(root)
    catalog_path = root / "catalogs" / f"{name}.json"
    if catalog_path.exists():
        old = read_json(catalog_path)
        previous = [root / item["path"] for item in old["tasks"]]
        tasks = list(dict.fromkeys(previous + list(tasks)))
    records = []
    allocations = {}
    for task in tasks:
        task = Path(task)
        manifest = read_json(task / "authoring/instance.json")
        source = manifest["provenance"]
        if manifest["evidence_mode"] == "measured_replay":
            group = source.get("campaign_id", source.get("source_id", ""))
            if group in allocations and allocations[group] != manifest["split"]:
                raise ValueError("One measured campaign cannot cross catalog outer partitions")
            allocations[group] = manifest["split"]
        records.append({"path": str(task.relative_to(root)), **{
            k: manifest[k] for k in ("instance_id", "family_id", "family_version", "spec_sha256", "scientific_sha256",
                                    "split", "evidence_mode", "generalization_track")}})
    ids = [x["instance_id"] for x in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate instances in catalog")
    scientific_ids = [x["scientific_sha256"] for x in records]
    if len(scientific_ids) != len(set(scientific_ids)):
        raise ValueError("Scientifically identical instances: vary evidence/pools/constraints, not just the seed")
    write_json(catalog_path, {"schema_version": "scitmax.catalog.v1",
                             "tasks": records, "source_allocations": allocations})
    job = {
        "schema_version": 1, "job_name": name, "jobs_dir": "jobs",
        "n_concurrent_trials": 4, "n_attempts": 1,
        "environment": {"type": "docker"},
        "agents": [{"name": "oracle"}],
        "tasks": [{"path": x["path"]} for x in records],
    }
    write_json(root / "catalogs" / f"{name}.job.yaml", job)
    return catalog_path
