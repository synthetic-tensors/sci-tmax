"""Authoring and Harbor orchestration CLI for scientific task families."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from .compiler import build_spec, compile_task, validate_task, write_catalog
from .data import ingest_csv, fetch_source, pack_report
from .families import FAMILIES, get_family, names
from .io import read_json, write_json


def parser():
    p = argparse.ArgumentParser(prog="scitmax", description=__doc__)
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("families", help="List the five implemented scientific families")
    g = s.add_parser("generate", help="Compile immutable native Harbor tasks")
    g.add_argument("--family", choices=["all"] + names() + list(FAMILIES.values()), default="all")
    g.add_argument("--count", type=int, default=1, help="Instances per selected family")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--difficulty", choices=["foundation", "standard", "challenge"], default="standard")
    g.add_argument("--split", choices=["train", "dev", "eval"], default="train")
    g.add_argument("--pack", type=Path, help="Canonical measured source pack; one family only")
    g.add_argument("--output", type=Path, default=Path("science/generated"))
    g.add_argument("--name", default="science")
    v = s.add_parser("validate", help="Check compiled assets and optional real Harbor schemas")
    v.add_argument("path", type=Path, help="Task directory or a SciTMax catalog JSON")
    v.add_argument("--native-harbor", action="store_true")
    i = s.add_parser("ingest", help="Import measured CSV with explicit column/unit/provenance metadata")
    i.add_argument("--input", type=Path, required=True)
    i.add_argument("--metadata", type=Path, required=True)
    i.add_argument("--output", type=Path, required=True)
    f = s.add_parser("fetch", help="Download a checksum-pinned public source")
    f.add_argument("--manifest", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    q = s.add_parser("pack-info")
    q.add_argument("path", type=Path)
    j = s.add_parser("job", help="Write a native Harbor JobConfig from an explicit task catalog")
    j.add_argument("--catalog", type=Path, required=True)
    j.add_argument("--output", type=Path, required=True)
    j.add_argument("--agent", default="oracle")
    j.add_argument("--model")
    j.add_argument("--attempts", type=int, default=1)
    j.add_argument("--concurrency", type=int, default=4)
    for command in ("run", "admit"):
        r = s.add_parser(command, help="Execute through native Harbor" if command == "run" else "Run native Harbor oracle/no-op admission")
        r.add_argument("--config", type=Path, required=True)
        r.add_argument("--root", type=Path, help="Task path base; default is config.parent.parent")
        if command == "admit":
            r.add_argument("--output", type=Path, default=Path("science/admission"))
            r.add_argument("--repeats", type=int, default=5)
    e = s.add_parser("export-rollouts", help="Export validated binary Harbor rollouts for learning")
    e.add_argument("jobs", nargs="+", type=Path)
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--mode", choices=["rl", "sft"], default="rl")
    e.add_argument("--policy-version", required=True)
    e.add_argument("--tokenizer-id", help="Exact tokenizer identity required for RL exports")
    e.add_argument("--chat-template-sha256", help="Exact chat-template SHA256 required for RL exports")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "families":
            result = [{"alias": n, "family_id": FAMILIES[n],
                       "title": get_family(n).TITLE,
                       "domain": get_family(n).DOMAIN, "field": get_family(n).FIELD}
                      for n in names()]
        elif args.command == "generate":
            if args.count <= 0 or args.count > 10000:
                raise ValueError("--count must be between 1 and 10000")
            selected = names() if args.family == "all" else [args.family]
            if args.pack and len(selected) != 1:
                raise ValueError("--pack requires one specific compatible family")
            pack = read_json(args.pack) if args.pack else None
            output = args.output.resolve()
            tasks = []
            modes = set()
            for family in selected:
                for seed in range(args.seed, args.seed + args.count):
                    spec = build_spec(family, seed, pack, args.difficulty, args.split)
                    modes.add(spec["evidence_mode"])
                    tasks.append(compile_task(spec, output))
            catalog = write_catalog(output, tasks, args.name)
            result = {"compiled": len(tasks), "catalog": str(catalog),
                      "native_job": str(catalog.with_suffix(".job.yaml")),
                      "evidence_modes": sorted(modes),
                      "note": "Compilation does not constitute Harbor runtime admission."}
        elif args.command == "validate":
            if args.path.is_dir():
                task_paths = [args.path]
            else:
                catalog = read_json(args.path)
                root = args.path.resolve().parent.parent
                task_paths = [root / x["path"] for x in catalog["tasks"]]
            result = [validate_task(p, args.native_harbor) for p in task_paths]
        elif args.command == "ingest":
            result = pack_report(ingest_csv(args.input, read_json(args.metadata), args.output))
        elif args.command == "fetch":
            result = {"path": str(fetch_source(read_json(args.manifest), args.output))}
        elif args.command == "pack-info":
            result = pack_report(read_json(args.path))
        elif args.command == "job":
            if args.attempts <= 0 or args.concurrency <= 0:
                raise ValueError("Attempts and concurrency must be positive")
            catalog = read_json(args.catalog)
            root = args.catalog.resolve().parent.parent
            agent = {"name": args.agent}
            if args.model:
                agent["model_name"] = args.model
            if args.agent == "terminus-2":
                agent["kwargs"] = {"collect_rollout_details": True, "enable_summarize": False}
            job = {"schema_version": 1, "job_name": args.output.stem,
                   "jobs_dir": str(root / "jobs"), "n_concurrent_trials": args.concurrency,
                   "n_attempts": args.attempts, "environment": {"type": "docker"},
                   "agents": [agent],
                   "tasks": [{"path": str(root / t["path"])} for t in catalog["tasks"]]}
            write_json(args.output, job)
            result = {"config": str(args.output.resolve()), "tasks": len(job["tasks"])}
        elif args.command in ("run", "admit"):
            from .admission import run_job, admit_catalog
            config = args.config.resolve()
            root = args.root.resolve() if args.root else config.parent.parent
            old = Path.cwd()
            out = args.output.resolve() if args.command == "admit" else None
            try:
                os.chdir(root)
                if args.command == "run":
                    result = asyncio.run(run_job(config))
                else:
                    result = asyncio.run(admit_catalog(config, out, repeats=args.repeats))
            finally:
                os.chdir(old)
        else:
            from .training import export_rollouts
            result = export_rollouts(args.jobs, args.output, mode=args.mode,
                                     policy_version=args.policy_version, tokenizer_id=args.tokenizer_id,
                                     chat_template_sha256=args.chat_template_sha256, strict=True)
        if hasattr(result, "model_dump"):
            result = result.model_dump(mode="json")
        print(json.dumps(result, indent=2, default=str, allow_nan=False))
        if args.command == "admit" and isinstance(result, dict) and result.get("accepted") is False:
            return 1
        return 0
    except (ValueError, OSError) as e:
        print(f"scitmax: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

