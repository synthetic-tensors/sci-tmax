"""Binary verification in Harbor's trusted, separate verifier environment.

Never execute submitted code. A malformed submission is a valid zero; corrupt
trusted evidence raises InfrastructureError and writes no reward.
"""
import argparse
import hmac
import json
import os
from pathlib import Path
from .families import get_family
from .io import read_json, write_json, file_sha256, digest


class InfrastructureError(RuntimeError):
    pass


def verify_evidence(spec, ledger_path, receipt_path):
    try:
        ledger = read_json(ledger_path)
        receipt = read_json(receipt_path)
    except (OSError, ValueError) as e:
        raise InfrastructureError("Trusted lab evidence is missing or corrupt") from e
    if not isinstance(ledger, dict) or not isinstance(receipt, dict):
        raise InfrastructureError("Trusted evidence must be structured objects")
    if ledger.get("schema_version") != "scitmax.ledger.v1":
        raise InfrastructureError("Unsupported ledger schema")
    if receipt.get("schema_version") != "scitmax.finalized.v1":
        raise InfrastructureError("Unsupported finalization receipt")
    if not hmac.compare_digest(str(receipt.get("ledger_sha256", "")), file_sha256(ledger_path)):
        raise InfrastructureError("Trusted ledger digest mismatch")
    for obj in (ledger, receipt):
        if obj.get("spec_sha256") != digest(spec):
            raise InfrastructureError("Trusted evidence scientific spec differs")
        if obj.get("instance_id") != spec["instance_id"] or obj.get("closed") is not True:
            raise InfrastructureError("Evidence is not bound to the closed task episode")
        if obj.get("health") != "healthy":
            raise InfrastructureError("Lab reported infrastructure failure")
    if not receipt.get("episode_nonce") or receipt["episode_nonce"] != ledger.get("episode_nonce"):
        raise InfrastructureError("Episode identity mismatch")
    if receipt.get("finish") != ledger.get("finish"):
        raise InfrastructureError("Final commitment differs from ledger")
    return ledger, receipt


def evaluate(spec_path, ledger_path, receipt_path, output_dir):
    try:
        spec = read_json(spec_path)
    except (OSError, ValueError) as e:
        raise InfrastructureError("Verifier scientific spec is unavailable") from e
    ledger, receipt = verify_evidence(spec, ledger_path, receipt_path)
    checks = {"healthy_finalized_ledger": True}
    commitments = receipt.get("finish")
    checks["final_submission_committed"] = isinstance(commitments, dict) and bool(commitments)
    output = Path(output_dir)
    # Agent-controlled missing/malformed files are normal, scored task failures.
    submission = None
    artifact_hashes_valid = bool(commitments)
    expected = {"/app/output/submission.json": output / "submission.json",
                "/app/output/report.md": output / "report.md"}
    for remote, local in expected.items():
        try:
            if not local.is_file() or local.is_symlink() or local.stat().st_size > 2 * 1024 * 1024:
                artifact_hashes_valid = False
            elif not hmac.compare_digest(str((commitments or {}).get(remote, "")), file_sha256(local)):
                artifact_hashes_valid = False
        except OSError:
            artifact_hashes_valid = False
    checks["committed_artifacts_match"] = artifact_hashes_valid
    try:
        submission = read_json(output / "submission.json", 2 * 1024 * 1024)
        checks["submission_is_object"] = isinstance(submission, dict)
    except (OSError, ValueError, UnicodeError):
        checks["submission_is_object"] = False
    result = {"passed": False, "checks": {}, "metrics": {}}
    if all(checks.values()):
        # Family implementations validate their submission inputs. Programmer
        # errors propagate, rather than becoming misleading scientific zeros.
        result = get_family(spec["family_id"]).grade(spec, submission, ledger)
        if not isinstance(result.get("passed"), bool):
            raise InfrastructureError("Family verifier did not return a boolean")
        if any(not isinstance(v, bool) for v in result.get("checks", {}).values()):
            raise InfrastructureError("Nonboolean scientific predicate")
    checks.update(result.get("checks", {}))
    passed = bool(all(checks.values()) and result["passed"])
    return {
        "schema_version": "scitmax.evaluation.v1",
        "instance_id": spec["instance_id"],
        "family_id": spec["family_id"],
        "family_version": spec["family_version"],
        "evidence_mode": spec["evidence_mode"],
        "episode_nonce": ledger["episode_nonce"],
        "reward": int(passed),
        "checks": checks,
        "metrics": result.get("metrics", {}),
        "budget_used": ledger.get("budget_used"),
        "rounds_used": ledger.get("rounds_used"),
    }


def write_result(result, log_dir):
    log = Path(log_dir)
    log.mkdir(parents=True, exist_ok=True)
    if (log / "reward.json").exists() or (log / "reward.txt").exists():
        raise InfrastructureError("Unexpected preexisting reward file")
    write_json(log / "metrics.json", result)
    tests = [{"name": k, "status": "passed" if v else "failed", "duration": 0}
             for k, v in result["checks"].items()]
    write_json(log / "ctrf.json", {"results": {"tool": {"name": "scitmax"},
               "summary": {"tests": len(tests), "passed": sum(t["status"] == "passed" for t in tests),
                           "failed": sum(t["status"] == "failed" for t in tests),
                           "pending": 0, "skipped": 0, "other": 0, "start": 0, "stop": 0},
               "tests": tests}})
    reward = result["reward"]
    if type(reward) is not int or reward not in (0, 1):
        raise InfrastructureError("Only binary integer rewards are allowed")
    temporary = log / ".reward.tmp"
    temporary.write_text(f"{reward}\n")
    os.replace(temporary, log / "reward.txt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default="/tests/private/spec.json")
    p.add_argument("--ledger", default="/state/ledger.json")
    p.add_argument("--receipt", default="/state/finalized.json")
    p.add_argument("--output", default="/app/output")
    p.add_argument("--logs", default="/logs/verifier")
    args = p.parse_args()
    try:
        result = evaluate(args.spec, args.ledger, args.receipt, args.output)
        write_result(result, args.logs)
    except InfrastructureError as e:
        Path(args.logs).mkdir(parents=True, exist_ok=True)
        write_json(Path(args.logs) / "infrastructure_error.json", {"error": str(e)})
        raise


if __name__ == "__main__":
    main()
