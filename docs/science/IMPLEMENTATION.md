# Scientific fork implementation

This document describes the implemented v1 fork. The accompanying
[design.md](design.md) preserves the broader design and its future phases.
Start with [README.md](../../README.md) for executable commands.

## What changed in TMax

The ZIP retains the complete tracked TMax snapshot at
`2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3`, including its original evaluation
assets and Open-Instruct source. It adds a separate scientific generation path
that emits native Harbor tasks. The original `rl_data` generator remains
available for its original work; it is not the scientific execution backend.

Only the upstream root README, Python project configuration and dependency
lock were modified. New implementation files live under the paths below.
`UPSTREAM_SNAPSHOT.json` records the source comparison and exact revisions.

| Component | Files | Implemented responsibility |
| --- | --- | --- |
| Family definitions | `scitmax/families/` | Scientific worlds or measured adapters, public contracts, fair references and deterministic binary grading |
| Data import | `scitmax/data.py`, `scripts/science/prepare_*_packs.py` | Checksum-pinned public sources, source-preserving preprocessing, canonical pack schema and local CSV ingestion |
| Compiler | `scitmax/compiler.py`, `contracts.py`, `io.py` | Deterministic instance identity, public/private asset separation, native Harbor leaves, explicit catalogs and immutable file hashes |
| Lab | `scitmax/lab.py`, `client.py`, `lab_cli.py` | Budgeted HTTP acquisition, pre-result forecasts, atomic reservations, durable episode state and final commitments |
| Public analysis | `scitmax/analysis_tools.py` | NumPy feature matrices, SVD ridge regression and aligned-sequence distances; no private data access or acquisition policy |
| Verification | `scitmax/verify.py` and each family | Trusted evidence integrity, data-only submissions, scientific predicates and exactly binary rewards |
| Native orchestration | `scitmax/admission.py` | Harbor JobConfig validation, normal jobs and repeated oracle/no-op admission |
| Learning bridge | `scitmax/training.py` | Native Harbor rollouts, reward validity, exact token/log-probability alignment and the copied learner's packing interface |
| Operator interface | `scitmax/cli.py` | Family generation, ingestion, validation, native jobs, admission and rollout export |
| Verification and CI | `tests/science/`, `scripts/science/`, `.github/workflows/science.yml` | Unit/integration checks, native schema checks and Docker acceptance |

Harbor owns the Trial lifecycle, agent interface, container creation,
artifact transport and separate verifier execution. The lab is a task service
inside that lifecycle. The host HTTP check script is explicitly a component
test, never a replacement execution backend for training or evaluation.

## Five worked families

| Family | Agent's scientific work | Binary scientific predicates | Public measured starter |
| --- | --- | --- | --- |
| Enzyme activity | Fit public mutation features, choose informative assays, revise predictions and select activity hits | Required number of newly measured hits; score bounds; sequence diversity; evidence consistency; budgets and acquisition conditions | FLIP2 IRED screen scores |
| Protein property | Learn a property landscape and find candidates in a specified two-sided interval | Both interval bounds; confirmed observations; aligned-sequence diversity; new recommendations and budgets | FLIP2 Hydro, one aligned 65-residue background |
| Compound assay allocation | Balance unequal assay costs, unavailable panels and multiple endpoints | Complete observed endpoint panels; every endpoint bound; declared descriptor diversity; valid new evidence and budget | Biogen clearance, solubility and efflux LOG columns |
| Target investigation | Establish matched controls, compare perturbations and confirm cellular-context hits | Control limits; declared endpoint bounds; group diversity; two confirmations outside the initially labeled set; source-backed evidence | Replogle K562 derived expression signature |
| Trial design | Compare variance calibrations, retention assumptions and sample sizes under a stated normal model | Error control, power and resource ceilings over the final scenario suite; both type-I and power evidence for two development designs | Explicit model calculations; no measured counterfactual clinical pack |

All families have real `build_instance`, `reference` and `grade` functions,
generated task instructions, executable reference entry points and adversarial
tests. The reference accesses the same public contract and budgeted lab API
available to the agent. It is not given the source's hidden outcome table.

Scientific reasoning is encouraged through uncertain outcomes, costs,
constraints, forecasts, sequential evidence and verified conclusions. A
nonempty reasoning statement is required, but its scientific quality is not
judged by a language model. Passing these tasks is not, by itself, proof of
mechanistic reasoning or an improvement over fixed acquisition baselines.

## Scaling and reproducibility

The delivered catalog has 37 concrete instances: five standard simulated
instances per family, plus three measured replay instances for each of the four
included source campaigns. The Replogle examples use the foundation tier.
Every bundled task is allocated to training. No independent evaluation split
is claimed for this small demonstration corpus.

For simulated tasks, a seed changes the scientific world and evidence. For
measured replay, a seed changes visible initial observations while retaining
the exact measured outcomes. Increasing seeds creates additional within-family
instances; it does not create additional independent source experiments.

The compiler binds the family, scientific contract, hidden outcome source,
code/resources, seed and split into an immutable identity. A separate
scientific digest detects duplicates that differ only in seed/metadata.
Catalog checks prevent one measured source campaign from crossing outer
partitions in that catalog. Cross-catalog identity auditing and a full
sequence/chemical/study overlap analysis remain necessary for research-grade
held-out evaluations.

To reproduce the bundled catalog, use the commands recorded in
`science/generated/REPRODUCE.md`. Increase `--count`, change the seed range or
use `foundation`, `standard` and `challenge` to construct further candidates.
Run native admission on the generated candidates before using them for
training. Admission validates reference feasibility and negative controls;
difficulty calibration additionally requires actual policy and baseline runs.

## Episode and reward contract

1. Harbor starts separate main and lab containers on a private internal
   network. Only public inputs, clients and numerical helpers enter main.
2. The agent commits candidate/assay choices, forecasts and a hypothesis
   before observing the batch. The lab reserves its full cost atomically.
3. The lab reveals only supported records. An identical retry reuses its
   result. A later repeated measurement keeps the same evidence identity and
   provides no additional independent information.
4. The agent writes `submission.json` and `report.md`, then commits their
   hashes with `finish`. Acquisition closes.
5. Harbor's trusted collection hook freezes the lab and collects the
   service-origin ledger and finalization receipt. The hook also runs for
   agents that never finish.
6. A separate verifier checks the task/episode binding, ledger digest,
   artifact hashes and family predicates. It writes exactly `0` or `1`.

An unsuccessful but healthy attempt is a valid zero. Missing or corrupt
trusted evidence, a supported observation that cannot be served, and verifier
programming errors are unscored infrastructure failures. They must not become
negative scientific examples. Continuous metrics remain diagnostics.

The agent gets 2 CPUs, 4 GiB RAM and a 600-second timeout. The lab has a
separate 0.5-CPU/512-MiB allocation. Its 600-second acquisition deadline starts
at service initialization, so image/agent setup after that point reduces
remaining acquisition time. The separate verifier has a 120-second timeout.
There are no per-attempt GPU jobs or online scientific model downloads.

## Runtime dependencies and installation

The project pins Harbor to
`cf4bd0043f4e3a91847edf1b799343caf74cf182` and includes `uv.lock`.
The task base is a digest-pinned Python 3.12.14 Bookworm image. NumPy 2.5.5
is installed from a requirements file with wheel hashes during image build.
The agent image also installs `tmux=3.3a-3` and `asciinema=2.2.0-1` before
runtime, because Harbor's default Terminus2 agent needs terminal tools while
the task network is offline. Those versions were checked against the official
[tmux](https://packages.debian.org/bookworm/tmux) and
[asciinema](https://packages.debian.org/bookworm/asciinema) package records.

The Debian top-level versions are pinned; transitive system packages resolve
from the signed Bookworm repositories at build time. Their actual installed
inventory is written to `/opt/science-system-packages.txt`. Retain the built
image digest when freezing a deployed benchmark. No built image digest is
claimed here because Docker builds were not executed in this workspace.

Source preprocessing can require NumPy, RDKit and h5py; the optional
`science-data` environment pins those dependencies. Cached features and small
derived packs are shipped, so per-attempt environments do not need those
heavy source-preparation workflows.

## Completed boundary and future phases

The completed v1 covers all five families, replay/simulation, native task
compilation, binary verification, local public/private CSV import, source
provenance, fair references, native admission and learner integration.
It supplies an engineering foundation for scientific RL experiments.

Physical instruments, arbitrary unmeasured protein/compound generation,
prospective biological validation, comprehensive clinical trial design,
organizational private-data governance and a calibrated independent research
benchmark are future extensions. They require their own scientific models,
data rights, evaluation and deployment work. The design document describes
those extension points; this implementation does not impersonate measured
evidence for them.

The exact checks completed here and the remaining Docker/model-training
checks are in [VALIDATION.md](VALIDATION.md).
