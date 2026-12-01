"""Oracle entry point: receives only the public contract and budgeted lab client."""
import argparse
import hashlib
import json
from pathlib import Path
from .client import LabClient
from .families import get_family


def run(public_path, output_dir, url):
    public = json.loads(Path(public_path).read_text())
    lab = LabClient(url)
    submission = get_family(public["family_id"]).reference(public, lab)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "submission.json"
    destination.write_text(json.dumps(submission, indent=2, allow_nan=False) + "\n")
    report = output / "report.md"
    report.write_text(
        "# Scientific investigation\n\n"
        + str(submission.get("reasoning", "See the structured scientific submission."))
        + "\n\nEvidence mode: " + public["evidence_mode"] + ".\n"
        + "Results establish the declared task predicate, not prospective therapeutic efficacy.\n"
    )
    hashes = {
        "/app/output/submission.json": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "/app/output/report.md": hashlib.sha256(report.read_bytes()).hexdigest(),
    }
    lab.finish(hashes)
    return submission


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", default="/app/data/task.json")
    parser.add_argument("--output", default="/app/output")
    parser.add_argument("--url", default="http://lab:8000")
    args = parser.parse_args()
    run(args.public, args.output, args.url)


if __name__ == "__main__":
    main()

