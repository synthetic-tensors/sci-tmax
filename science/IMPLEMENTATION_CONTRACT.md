# Shared implementation contract (contributors)

Package: `scitmax` at repository root. Python >=3.12. Runtime uses standard library only; optional data import libraries can be separate. This is a Harbor task compiler; no replacement sandbox loop.

Each family module exports:
- `FAMILY_ID`, `DOMAIN`, `FIELD`, `TITLE`
- `build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard") -> dict`
- `reference(public: dict, lab) -> dict` (returns final submission, sees PUBLIC only)
- `grade(spec: dict, submission: dict, ledger: dict) -> dict` with `passed: bool`, `checks: dict[str,bool]`, `metrics: dict`. Grade is pure and sees private evidence.

Instance spec keys: `schema_version="scitmax.instance.v1"`, `family_id`, `family_version="1.0.0"`, `instance_id` (root compiler assigns final stable digest), `seed`, `domain`, `field`, `evidence_mode` (`simulation` or `measured_replay`), `public`, `private`, `lab`, `provenance`.

`public`: title, objective, instructions (list[str]), candidates (list[dict] each `id`, optional `features`, `sequence`, `smiles`, `design`, metadata), assays (list[dict] each `id`, unit, description, cost), initial_observations (list of canonical observations), success (public thresholds/constraints), optional audit_candidates and family-specific context. Candidate IDs opaque/stable; public labels only in initial_observations.

`private.outcomes`: dict[candidate_id][assay_id] -> finite numeric value OR observation dict with `value`, optional `unit`, `quality`, `source_record_id`. Only actual available pairs included. `private` may additionally hold audit labels/scenarios and review witnesses. `lab`: budget (number), max_rounds (int), max_batch_size (int), max_requests (int default128), repeat_policy="same_record_no_new_information". `provenance`: source_id, observation_kind, licence, source_url, source_release, source_checksum; simulation includes simulator_version and explicit generated provenance.

Canonical observation: candidate_id, assay_id, value, unit, observation_kind (`simulated` or `historical_measurement`), source_record_id, cost. Ledger `observations` includes every released observation (initial data separately in public), `commits` accepted transactions, `budget_used`, `rounds_used`, `episode_nonce`, `instance_id`, `closed`, `finish` (submitted artifact hashes or null), `health`.

Lab client interface (runtime agent/root supplies): `describe()`, `budget()`, `observe(experiments: list[dict], *, hypothesis: str="", idempotency_key: str|None=None) -> list[dict]`, `finish(hashes: dict)`. Each experiment has candidate_id, assay_id, prediction (`{"mean": finite_number}`) as scientific forecast. `observe` performs atomic commit/run/results; callers explicitly choose batches. `history()` returns current authorized ledger. Repeat acquired observation has no extra cost or information. All requests bounded server-side. Family references may use helpers and standard-library math/statistics but no access to private spec/hidden labels.

Grades must reject malformed/unsupported/nonfinite submissions, fabricated evidence, missing required measurements, budget/round violations; core verifier also checks trusted finalized receipt, ledger integrity and submission hash. Return binary boolean, metrics separate. Reference submission should include concise `reasoning` and evidence IDs/choices as appropriate. References must not use hidden data; valid failure is 0, infrastructure errors raise with no reward.

Canonical measured data pack: schema_version `scitmax.pack.v1`, source_id, family_id, evidence_mode `measured_replay`, provenance, candidates list, assays list, observations list (candidate_id,assay_id,value,unit,source_record_id), initial_candidate_ids optional, context dict, success dict, split/group metadata. Build instances must split visible initial vs budgeted query; fixed IDs measured outcomes never fabricated. Reject incompatible pack/insufficient coverage. Family agent owns pack support logic; root owns ingestion/export CLI.

Root owns compiler, CLI, shared reference runner/verifier entry, catalog, provenance/data import, learner bridge, docs and integrated tests. Agent runtime owns scitmax/lab.py + client.py + lab_cli.py + tests/science/test_lab.py. Agent molecules owns families/enzyme.py,protein.py,compound.py and tests/science/test_molecular_families.py. Agent study owns families/target.py,trial.py and tests/science/test_study_families.py. Do not edit overlapping files. Root will supply registry __init__.py. Communicate schema needs immediately.
