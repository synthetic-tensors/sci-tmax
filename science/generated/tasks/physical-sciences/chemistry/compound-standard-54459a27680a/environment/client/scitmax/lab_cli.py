"""Agent-facing CLI; all scientific authorization remains in the lab service."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from scitmax.client import LabClient, LabClientError


def _print_result(result: object, output: Path | None = None) -> None:
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output is None:
        print(text, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)


def _artifact_hash(path: Path) -> tuple[str, str]:
    if not path.is_absolute():
        path = path.absolute()
    if not path.is_file():
        raise ValueError(f"Artifact is not a regular file: {path}")
    if path.stat().st_size > 67_108_864:
        raise ValueError("An artifact exceeds the 64 MiB client limit")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return path.as_posix(), digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=None, help="Defaults to SCIENCE_LAB_URL or http://lab:8000")
    parser.add_argument("--timeout", type=float, default=30.0)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("describe", "budget", "history"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path)
    for name in ("commit", "observe"):
        command = commands.add_parser(name)
        command.add_argument("--file", type=Path, required=True, help="JSON request containing experiments, hypothesis and optional idempotency_key")
        command.add_argument("--output", type=Path)
    for name in ("run", "results"):
        command = commands.add_parser(name)
        command.add_argument("--commit-id", required=True)
        command.add_argument("--output", type=Path)
    finish = commands.add_parser("finish")
    finish.add_argument("--submission", type=Path, required=True)
    finish.add_argument("--artifact", type=Path, action="append", default=[])
    finish.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    client = LabClient(args.url, timeout=args.timeout)
    try:
        if args.command in {"describe", "budget", "history"}:
            result = getattr(client, args.command)()
        elif args.command in {"commit", "observe"}:
            if args.file.stat().st_size > 1_048_576:
                raise ValueError("Request file exceeds 1 MiB")
            request = json.loads(args.file.read_text())
            if not isinstance(request, dict) or set(request) - {"experiments", "hypothesis", "idempotency_key"}:
                raise ValueError("Request must contain experiments and optional hypothesis/idempotency_key")
            result = getattr(client, args.command)(
                request["experiments"], hypothesis=request.get("hypothesis", ""),
                idempotency_key=request.get("idempotency_key"),
            )
        elif args.command in {"run", "results"}:
            result = getattr(client, args.command)(args.commit_id)
        else:
            hashes = dict(_artifact_hash(path) for path in [args.submission, *args.artifact])
            result = client.finish(hashes)
        _print_result(result, args.output)
        return 0
    except LabClientError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": str(exc)}}), file=sys.stderr)
        return 3 if exc.status >= 500 else 2
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"error": {"code": "invalid_input", "message": str(exc)}}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
