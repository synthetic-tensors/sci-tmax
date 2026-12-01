#!/usr/bin/env python3
"""Check a compiled catalog through real HTTP lab and trusted binary verifier.

This is a component validation tool, not a Harbor executor or fallback. It
does not establish container isolation or replace native Docker admission.
Reference policies receive only the public contract and budgeted HTTP client.
All temporary episode state is removed after each check.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scitmax.compiler import validate_task
from scitmax.io import read_json, write_json
from scitmax.lab import LabStore, make_server
from scitmax.reference_runner import run as run_reference
from scitmax.verify import evaluate, write_result


def check_episode(task: Path, *, reference: bool) -> dict:
    """Create one isolated temporary episode and exercise normal public APIs."""
    spec = read_json(task / "environment/lab/private/spec.json")
    with tempfile.TemporaryDirectory(prefix="scitmax-component-") as directory:
        root = Path(directory)
        state, output = root / "lab-state", root / "agent-output"
        server = make_server(spec, state)
        worker = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        started = time.monotonic()
        try:
            if reference:
                url = f"http://127.0.0.1:{server.server_address[1]}"
                run_reference(task / "environment/public/task.json", output, url)
            LabStore(state).freeze()
            result = evaluate(task / "tests/private/spec.json",
                              state / "ledger.json", state / "finalized.json", output)
            write_result(result, root / "verifier-logs")
            expected = 1 if reference else 0
            if (result["reward"] != expected
                    or (root / "verifier-logs/reward.txt").read_text() != f"{expected}\n"):
                raise ValueError(f"Unexpected {'reference' if reference else 'no-op'} result: {result}")
            return {"reward": result["reward"], "budget_used": result["budget_used"],
                    "rounds_used": result["rounds_used"],
                    "elapsed_seconds": round(time.monotonic() - started, 4),
                    "checks": result["checks"], "metrics": result["metrics"]}
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    catalog_path = args.catalog.resolve()
    corpus_root = catalog_path.parent.parent
    catalog = read_json(catalog_path)
    rows = []
    for record in catalog["tasks"]:
        task = corpus_root / record["path"]
        try:
            validate_task(task)
            row = {"instance_id": record["instance_id"], "path": record["path"],
                   "family_id": record["family_id"], "evidence_mode": record["evidence_mode"],
                   "spec_sha256": record["spec_sha256"],
                   "reference": check_episode(task, reference=True),
                   "no_op": check_episode(task, reference=False), "passed": True}
        except Exception as error:
            row = {"instance_id": record["instance_id"], "path": record["path"],
                   "passed": False, "error": f"{type(error).__name__}: {error}"}
        rows.append(row)
        print(f"{'PASS' if row['passed'] else 'FAIL'} {record['instance_id']}", flush=True)
    passed = bool(rows) and all(row["passed"] for row in rows)
    report = {"schema_version": "scitmax.component_references.v1",
              "created_at": datetime.now(timezone.utc).isoformat(),
              "passed": passed, "tasks_checked": len(rows), "tasks": rows,
              "execution": "host_component_test_with_real_http",
              "container_execution": "not_performed",
              "scope": "Public references and healthy no-ops; not native Harbor admission or scientific validation."}
    write_json(args.output, report)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
