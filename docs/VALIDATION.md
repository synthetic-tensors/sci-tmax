# Verification record

This report separates implemented source, executed component checks and
unexecuted deployment checks. The checks establish software behavior under
the stated contracts; they do not establish prospective biological or
clinical validity.

## Executed checks

| Check | Observed result | Evidence |
| --- | --- | --- |
| Complete scientific test suite | **88 tests passed**, zero failures, errors or skips | `verification/unit_tests.json`, `verification/unit_tests.log` |
| Python package build | Wheel built successfully; all five family modules and exact agent requirements included | `verification/package_build.json` |
| Bundled reference policies | **37 of 37 earned reward 1** through actual HTTP acquisition, output commitment, trusted freeze and binary verification | `verification/bundled_references.json` |
| Bundled healthy no-ops | **37 of 37 earned valid reward 0** through the same component verifier path | `verification/bundled_references.json` |
| Native Harbor task models | **37 of 37 task packages accepted** by the installed pinned framework | `verification/native_harbor.json` |
| Native explicit job configuration | **One 37-task job accepted**, with all task paths resolving | `verification/native_harbor.json` |
| Native separate-verifier selection and artifacts | Dedicated `tests/` image selected; no declared artifact collisions; ledger/receipt originate from `lab` | `verification/native_harbor.json` |
| Private Compose topology and agent prerequisites | Static checks passed, including pinned build-time terminal-tool declarations | `verification/native_harbor.json` |
| Docker preflight | **Blocked: Docker is not installed**; no container trial performed | `verification/container_preflight/smoke-report.json` |

The verification environment used Python **3.12.14**, NumPy **2.5.5** and
the actual Harbor **0.27.0** package checked out at
`cf4bd0043f4e3a91847edf1b799343caf74cf182`. Native schema checks use that package,
not locally invented substitutes for its models.

The 37 instances comprise eight enzyme, eight protein, eight compound, eight
target and five trial-design tasks. Twenty-five use explicitly simulated
scientific worlds and twelve use four measured source campaigns. All are
training examples. See `science/generated/REPRODUCE.md` for generation commands.

## What the tests cover

The suite checks deterministic generation and meaningful seed variation;
fair reference feasibility across difficulties; scientific threshold and
diversity failures; exact normal-model operating characteristics; matched
controls; new target confirmations; and complete development evidence for
trial-design comparisons.

Data tests cover source checksums, source train/validation exclusions,
missing values, duplicate identities, censored values, inappropriate label
features, nonfinite JSON, unsupported clinical-registry counterfactuals and
the named benchmark-campaign exposure gate. Molecular fixtures retain exact
source values, units and source-record identifiers.

Lab tests exercise actual HTTP calls and concurrent requests, atomic budget
reservations, idempotent commitment/execution, repeat-evidence semantics,
restart durability, deadlines, request bounds, unsupported actions,
infrastructure failures and absence of HTTP private/admin endpoints.

Integration tests exercise committed-artifact tampering, malformed
submissions, missing submissions, corrupt trusted ledgers, mismatched specs,
Unicode provenance hashing, private-data canaries and compiled packages
imported independently of the source checkout. Malformed agent submissions
are scored zero; invalid trusted evidence produces no reward.

Training tests use real Harbor schemas and representative native result
fixtures. They check valid-zero preservation, invalid-result exclusion,
binary-only rewards, task/policy lineage, held-out-task rejection, exact
token/log-probability alignment, completion-only masks and per-episode
identity at the Open-Instruct packing boundary. Fixture validation is not
presented as a completed model rollout or optimization run.

The full suite includes 27 molecular and 135 target/trial simulated
seed/difficulty reference subcases inside its test methods. The separate
bundled-catalog check runs the actual final 37 task specifications with a
real local HTTP service. Counts of test methods, scenario subcases,
instances, source campaigns and trials are different quantities.

## What has not run

**No Docker image build or native container trial was executed in this
workspace.** The native models and static topology passed, but those checks
cannot prove that a container launches, that its package mirrors are
reachable at build time or that network isolation holds at runtime.

The checked-in acceptance script uses real Harbor Docker jobs. It runs
oracle/no-op admission plus a fixed diagnostic agent that checks lab access,
private-file/socket absence, representative denied external TCP connections,
absence of HTTP freeze access and availability of `tmux`/`asciinema` in main.
It stops explicitly if Docker is unavailable and does not substitute host
execution. The GitHub Actions workflow is authored but has not been run here.

No LLM provider was called for a scientific policy attempt. No GPU training,
weight update or prospective physical experiment was performed. The
Torch-dependent call into the original Open-Instruct tensor packer was not
executed because its distributed training dependencies are not installed in
this authoring environment; its pure Python argument/mask boundary is tested.

## Re-run the checks

From the repository root:

```bash
uv sync --locked
uv run python -m unittest discover -s tests/science -v
uv run python scripts/science/validate_harbor.py science/generated --job science/generated/catalogs/science.job.yaml --cwd science/generated
uv run python scripts/science/check_references.py --catalog science/generated/catalogs/science.json --output science/component_references.json
```

On a Docker-capable machine, test all bundled instances:

```bash
uv run python scripts/science/container_smoke.py --config science/generated/catalogs/science.job.yaml --root science/generated --output science/container_results --repeats 1 --concurrency 1
```

That command attempts 111 native trials: 37 oracle, 37 no-op and 37 diagnostic
isolation trials. The included CI workflow creates one fresh task per family
and runs the corresponding smaller 15-trial smoke gate. Admission intended
for training release should additionally repeat oracle/no-op runs, for example:

```bash
uv run scitmax admit --config science/generated/catalogs/science.job.yaml --repeats 5 --output science/admission
```

## Scientific limits of this release

The measured packs preserve historical measurements and missingness. They
support finite replay; they cannot measure arbitrary unobserved sequences,
molecules or perturbations. The Replogle derived signature is one illustrative
cellular phenotype, and its threshold calibration is within the same training
pool. It has no fabricated viability endpoint or independent-cell uncertainty.

The current Replogle starter is a foundation acquisition exercise. Passing
references do not show that adaptive acquisition outperforms random or fixed
designs. The other families likewise need explicit policy/baseline comparisons
before their difficulty or scientific-reasoning demands can be characterized.
The verifiers grade objective outcomes and evidence consistency; they do not
establish mechanistic understanding from the prose explanation.

Clinical tasks use a stated two-arm continuous normal model, deterministic
retention and a finite final scenario suite. Their calculations are exact for
that model. They are not patient-level evidence, a complete clinical protocol
assessment or authorization to conduct a study.

Source campaign separation, external evaluation, scientific review and a
deployment-specific private-data policy remain necessary for broader claims.
The archived design document describes these later phases. Engineering
readiness of a task family and validation of its scientific interpretation
should be reported separately.
