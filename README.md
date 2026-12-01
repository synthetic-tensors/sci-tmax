# SciTMax: scientific task families for Harbor

This is a working scientific extension of the full TMax source snapshot at
`2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3`. It compiles five scientific families
into ordinary Harbor tasks and evaluates each valid attempt with **exactly 0 or 1**.

Harbor owns task execution, containers, agents, jobs, artifact collection and
separate verification. The new package implements scientific data contracts,
family construction, a budgeted lab sidecar, reference policies, binary
verifiers, admission orchestration and a strict learner-data bridge.

The original TMax code and evaluation assets are retained. Scientific generation
uses `scitmax` directly; it does not pass through the older text-truth/Apptainer
generator or convert another sandbox format into Harbor.

## Implemented families

| CLI alias | Scientific task | Available evidence |
| --- | --- | --- |
| `enzyme` | Acquire activity assays, update predictions and confirm diverse activity hits | Explicit synthetic landscapes with epistasis; real FLIP2 IRED screen-score replay |
| `protein` | Find diverse candidates inside a stability/property interval | Explicit synthetic landscapes; real FLIP2 Hydro replay |
| `compound` | Allocate unequal-cost assays and confirm complete multi-endpoint panels | Explicit synthetic landscapes; real Biogen ADME replay |
| `target` | Use controls and budgeted perturbation measurements to confirm fresh cellular-signature hits | Explicit cellular simulator; real Replogle K562 Perturb-seq derived-signature replay |
| `trial` | Compare designs across declared variance/retention scenarios while meeting error, power and resource bounds | Explicit fixed two-arm normal-model calculations; no invented patient outcomes |

The four measured starter packs are included under `science/packs/` with source
checksums, transformations and attribution. They are training examples with
illustrative task thresholds, not new claims of benchmark independence or
prospective biological validation. The target measured starter is deliberately
a foundation-level acquisition task; an advantage from adaptive acquisition
has not been established for that starter. Successful reference runs and
sequential API use alone do not establish an adaptive advantage for the other
measured starters; that claim requires a comparison with fixed-acquisition and
random baselines under the same budgets.

The Replogle task requires two confirmed candidates absent from the initial
labeled set, plus matched-control evidence, using its single recorded expression
endpoint. The clinical task requires error/power comparisons for two designs
and independent final scenario checks under an explicit analytical model.
Neither task treats those measurements or calculations as clinical validation.

## Quick start

Python 3.12 and a working Docker Engine with Compose are needed for Harbor
execution. Generation, data checks and most component tests can run without
Docker. The lab and verifier use the Python standard library; the agent image
also includes pinned NumPy, generic analysis helpers and the terminal tools
required by Harbor's default Terminus2 agent. Those tools are installed during
image build so the agent can start with the task network offline.

From the extracted repository root:

```bash
uv sync --locked
uv run scitmax families
uv run scitmax generate --family all --count 3 --seed 100 --output science/my_corpus
uv run scitmax validate science/my_corpus/catalogs/science.json --native-harbor
uv run scitmax admit --config science/my_corpus/catalogs/science.job.yaml --repeats 5 --output science/admission
```

The first command installs the exact Harbor revision pinned in `pyproject.toml`
and `uv.lock`. A standard `python -m pip install -e .` installation is also
supported. `python -m scitmax` is equivalent to the console command.

The ZIP includes a generated demonstration corpus under `science/generated/`.
It contains 37 instances: 25 simulations across all five families and 12
measured replays across the four public source campaigns. All are training
examples; `science/generated/REPRODUCE.md` records the generation commands.
Its native task schema and component behavior were checked; Docker admission
has not run in the authoring workspace because that workspace has no Docker
daemon. See `docs/science/VALIDATION.md` for the exact verification record.

### Use the included measured data

```bash
uv run scitmax generate --family enzyme --pack science/packs/ired.json --count 10 --seed 200 --output science/ired_corpus
uv run scitmax generate --family protein --pack science/packs/hydro.json --count 10 --seed 200 --output science/hydro_corpus
uv run scitmax generate --family compound --pack science/packs/biogen_adme.json --count 10 --seed 200 --output science/adme_corpus
uv run scitmax generate --family target --pack science/packs/replogle_target.json --count 10 --seed 200 --difficulty foundation --output science/target_corpus
```

Each seed changes the visible initial evidence or simulated scientific world.
Measured outcomes never change across seeds. Family construction checks source
compatibility, coverage and bounded feasibility conditions; Harbor admission
remains necessary to establish that a task can be completed in its deployed
environment. Catalog generation rejects scientifically identical instances
masquerading as new examples.

For more tasks, increase `--count` and choose a new seed range. Keep the same
family, dataset and verifier versions when comparing policies. A changed source
implementation changes the generated instance identity. Use a fresh corpus
directory for a new implementation version.

### Run an agent

Create a native job file from a catalog:

```bash
uv run scitmax job --catalog science/my_corpus/catalogs/science.json --output science/agent_job.json --agent terminus-2 --model '<provider/model>' --attempts 4 --concurrency 4
uv run scitmax run --config science/agent_job.json --root .
```

Configure model-provider credentials through Harbor's supported environment
configuration. They are not embedded in task files. The default profile runs
the agent/model harness outside the offline task network.

Harbor can also run an individual leaf directly:

```bash
harbor run -p <task-directory> -a oracle -e docker
harbor run -p <task-directory> -a nop -e docker
```

Harbor's `-k` repeats attempts; it does not generate new scientific instances.
Local dataset discovery is not recursive through the domain/field hierarchy.
Use the generated explicit job manifests for mixed-domain corpora.

## Task structure and execution

Every generated leaf follows `tasks/<domain>/<field>/<instance-slug>/`.

| Path | Role |
| --- | --- |
| `instruction.md` | Fully resolved scientific task and output requirements |
| `task.toml` | Native Harbor resources, artifacts and separate-verifier configuration |
| `environment/Dockerfile` | Agent image containing only public inputs and clients |
| `environment/docker-compose.yaml` | Agent and lab on a task-private internal network |
| `environment/lab/` | Private observation store and authoritative transactional lab |
| `solution/solve.sh` | Fair reference using only the public contract and lab API |
| `tests/Dockerfile`, `tests/test.sh` | Dedicated no-network binary verifier |
| `authoring/instance.json` | Scientific identity, provenance, code/image hashes and review status |

The Docker base image is pinned by digest. Dependencies are installed at image
build time. Agent and lab containers have separate filesystems; neither a
Docker socket nor a shared writable private-data volume is mounted.

### Experimental semantics

The lab enforces pre-result forecasts, atomic batch commitment, one unresolved
round, action availability, idempotency, budgets, round limits and request
limits. A stored measurement repeated under a new request provides the same
evidence, not an independent replicate. Missing historical measurements remain
unavailable.

Each Harbor Trial receives fresh SQLite-backed service state and an episode
nonce. `finish` commits hashes of the final submission/report and closes
acquisition. Harbor's trusted collection hook freezes the service even if the
agent never finishes, then transfers service-origin evidence into the separate
verifier.

The verifier checks the sealed ledger, scientific-spec hash, task/episode
identity, output commitments and scientific predicates. It never executes
submitted analysis code or unpickles submitted models.

### Rewards

The only authoritative reward file is `/logs/verifier/reward.txt`, containing
`0` or `1`. Continuous scientific metrics are recorded in `metrics.json` and
individual checks in `ctrf.json`.

A healthy but unsuccessful investigation is a valid zero. Corrupt trusted
evidence, unavailable supported observations or verifier failures are unscored
infrastructure errors. The learner bridge checks Harbor's actual
`TrialResult.reward_valid` and rejects nonbinary output.

## Data and scientific scope

See [DATA.md](docs/science/DATA.md) for exact sources and preprocessing. The
preparation scripts can reconstruct the measured packs from checksum-pinned
downloads:

```bash
uv sync --locked --extra science-data
uv run python scripts/science/prepare_molecular_packs.py --help
uv run python scripts/science/prepare_target_pack.py --help
```

The large raw Perturb-seq matrix is not duplicated in the ZIP; the small derived
pack and reproducible extraction script are included. The script verifies the
author-provided source bytes before extracting the declared signature.

For an additional measured CSV, provide explicit source, unit, feature,
partition and success metadata:

```bash
uv run scitmax ingest --input /path/to/source.csv --metadata /path/to/source-metadata.json --output science/packs/custom.json
uv run scitmax pack-info science/packs/custom.json
```

Importing a private CSV uses the same local contract. The software does not
automatically upload packs or tasks. Organizational access controls, retention
and model routing remain deployment configuration.

The AMY_BACSU amylase campaign is reserved by the compiler's exposure gate when
building training tasks, because it overlaps an existing Terminal-Bench-Science
task. The fork does not copy that benchmark's prompts, solutions or fixtures
into its scientific training tasks. The built-in gate matches declared
provenance identifiers; it is not a complete sequence- or measurement-level
overlap detector. Source aliases and duplicated experimental records still
require an explicit contamination audit before claiming independent evaluation.

## Learning integration

`scitmax.training.HarborRolloutProvider` launches native Harbor Jobs and returns
validated rollout records. The external learner owns weight updates. The
bridge preserves valid zero rewards, excludes invalid infrastructure outcomes,
binds task and policy identity, and constructs completion-only masks from
Harbor's exact token/log-probability records.

```bash
uv run scitmax export-rollouts science/my_corpus/jobs --output science/rollouts.jsonl --mode rl --policy-version '<checkpoint-id>' --tokenizer-id '<exact-tokenizer-id>' --chat-template-sha256 '<64-character-sha256>'
```

RL export fails explicitly when the selected agent/provider did not produce
the required token IDs or log probabilities. It does not invent them from
trajectory text. Explicit `--mode sft` supports successful-demonstration export,
including an ATIF fallback where available. See
[TRAINING.md](docs/science/TRAINING.md) for record and batching semantics.

No model weights were trained while preparing this ZIP. The original Open
Instruct training source is retained. `pack_for_open_instruct` connects validated
Harbor records to its existing sequence packer and accepts learner-computed
per-episode advantages; the learner still owns the optimization loop. The
Torch-dependent packing call has not been executed in the authoring workspace.

## Verification and CI

```bash
uv run python -m unittest discover -s tests/science -v
uv run python scripts/science/validate_harbor.py science/generated --job science/generated/catalogs/science.job.yaml --cwd science/generated
uv run python scripts/science/container_smoke.py --help
```

The native Docker acceptance script fails clearly when Docker is unavailable;
it has no host-execution fallback. The GitHub Actions workflow
`.github/workflows/science.yml` runs the component suite, compiles all five
families, validates native configurations and runs actual Harbor oracle,
no-op and isolation-probe trials on Docker.

The included [design document](docs/science/design.md) explains the scientific
architecture and future private/lab extensions. The implemented v1 observation
backends are measured replay and explicit simulation. Physical instrument
dispatch, prospective experimental validation, novel-sequence surrogate
evaluation and independently reviewed research-benchmark release remain later
work; the code does not label any of them completed.

See [IMPLEMENTATION.md](docs/science/IMPLEMENTATION.md) for the file-level change
map, family contracts, scaling semantics and exact boundary of this release.

## Licence and attribution

The upstream repository licence is retained. Source datasets keep their own
terms, notices and original publication attribution under `science/packs/`.
The generated tasks use the project's own `scitmax/` namespace. Following
Terminal-Bench-Science's task structure does not make this an official
Terminal-Bench-Science release.

