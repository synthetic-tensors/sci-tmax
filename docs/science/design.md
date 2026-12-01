> Implementation note: this architecture document predates the code in this archive. See [README.md](../../README.md) and [VALIDATION.md](VALIDATION.md) for implemented features and actual checks; roadmap items are not claims of completion.

# SciTMax: Harbor-native scientific task families

**Status:** Proposed engineering design, version 0.2  
**Updated:** 28 November 2026  
**Purpose:** A TMax fork that generates scalable scientific task families, executes every task through Harbor, follows Terminal-Bench-Science task conventions, and trains/evaluates with binary rewards  
**Audience:** Research engineers, ML engineers, computational scientists, and scientific reviewers

| Inspected project | Pinned revision | Role in the design |
| --- | --- | --- |
| [TMax](https://github.com/hamishivi/tmax) | `2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3` | Task-generation ideas, teacher/agent code and optional RL optimiser |
| [Harbor](https://github.com/harbor-framework/harbor) | `cf4bd0043f4e3a91847edf1b799343caf74cf182`; package version `0.27.0` | Canonical task format, environments, agents, trials/jobs, verification and results |
| [Terminal-Bench-Science](https://github.com/harbor-framework/terminal-bench-science) | `50cbed2961c727f85e5af38b0e4fb6b00a28eff0` | Scientific task structure, separate-verifier pattern, binary rewards and review conventions |

This revision incorporates the requested experimental design, lab-in-the-loop behaviour and scientific reasoning across enzyme design, protein design, compound optimisation, target discovery and clinical trial design. Public datasets, CPU-minute attempts and cached scientific features/predictions are the first implementation target. Private datasets and physical laboratories are later extensions.

**The central unit is a reviewed scientific task family that compiles into many ordinary Harbor tasks.** Every valid attempt receives exactly `0` or `1`. Scientific metrics explain the result but never supply fractional training rewards. Multiple experiment rounds take place inside one Harbor trial.

Version 0.2 supersedes the earlier proposal for a separate `ScientificSandboxEnv`, a Harbor conversion path and weighted fractional rewards. Harbor now owns the complete task-execution lifecycle. An external learner may update model weights, using Harbor-produced trajectories and rewards; it does not implement another environment or verifier.

Repository observations describe the pinned revisions. New modules, contracts, budgets, thresholds and acceptance targets are **proposals**, not implemented functionality or measured performance. Source and documentation inspection was performed; no container trial, data ingestion, task generation, model training or physical experiment was run for this document. Example source references must resolve to immutable hashes before a task can be released.

## Contents

1. [Executive decisions](#1-executive-decisions)
2. [What changes in TMax](#2-what-changes-in-tmax)
3. [Harbor architecture and task structure](#3-harbor-architecture-and-task-structure)
4. [Family, instance and scientific data contracts](#4-family-instance-and-scientific-data-contracts)
5. [Dataset ingestion and evaluation partitions](#5-dataset-ingestion-and-evaluation-partitions)
6. [Scientific task families and scaling](#6-scientific-task-families-and-scaling)
7. [Public dataset starting set](#7-public-dataset-starting-set)
8. [Experiment broker and lab interface](#8-experiment-broker-and-lab-interface)
9. [Making scientific reasoning necessary](#9-making-scientific-reasoning-necessary)
10. [Binary verifiers and scientific acceptance](#10-binary-verifiers-and-scientific-acceptance)
11. [Worked task-family specifications](#11-worked-task-family-specifications)
12. [Family compiler and task admission](#12-family-compiler-and-task-admission)
13. [Harbor execution and compute](#13-harbor-execution-and-compute)
14. [Training and curriculum](#14-training-and-curriculum)
15. [Evaluation and release gates](#15-evaluation-and-release-gates)
16. [Private data and real laboratories](#16-private-data-and-real-laboratories)
17. [Implementation roadmap](#17-implementation-roadmap)
18. [Risks, decisions and definition of done](#18-risks-decisions-and-definition-of-done)
19. [Sources](#19-sources)

## 1. Executive decisions

### 1.1 Product definition

SciTMax is a **scientific task-family factory for Harbor**. It converts reviewed datasets and scientific problem definitions into reproducible, executable investigations. A typical agent reads assay context and initial evidence, commits predictions, selects a batch of experiments, receives permitted observations, updates its analysis and submits an evidence-supported decision.

Success can mean finding suitable candidates, discriminating identifiable hypotheses, meeting statistical design requirements, or reaching a supported no-go decision where that outcome is explicitly defined. Success is always a verifiable predicate over declared outputs and trusted observations. Free-form scientific plausibility alone is insufficient.

The first release provides laboratory-like feedback through historical measurements and declared simulators. It trains useful experimental behaviour within those environments. Prospective validation requires actual new experiments.

### 1.2 Architectural decisions

| Decision | Required behaviour |
| --- | --- |
| Harbor throughout | Use Harbor for task configuration, environment lifecycle, agent execution, reference attempts, verification, evaluation jobs, results and trajectories. |
| Terminal-Bench-Science structure | Emit an ordinary task directory with `instruction.md`, `task.toml`, `environment/`, `solution/solve.sh` and `tests/test.sh`; include a separate verifier image, task card and authoring evidence. |
| Families are the source of scale | Review a family contract, dataset adapter, parameter bounds, reference strategy and verifier; deterministically instantiate many valid scientific scenarios. |
| Binary reward | Write exactly `0` or `1` to one Harbor reward file. Diagnostics are separate. |
| One trial, several experiments | Keep experiment rounds within one task and one final verifier. Experimental observations are feedback, not intermediate reward. |
| Trusted scientific services | Place hidden replay outcomes and the authoritative experiment ledger in a Harbor-managed sidecar; transfer final state from that service to a separate verifier. |
| Evidence before prose | Determine data eligibility, partitions, objectives and feasibility before generating instructions. |
| Reviewed verifiers | Instantiate maintained scientific predicates. LLMs can propose scenarios or wording, but cannot invent outcomes or rewrite pass criteria. |
| CPU-minute profile | Cache expensive features offline; use small tables, CPU models and bounded simulations during attempts. |
| One execution interface for learning | A learner consumes Harbor trials and exact rollout data. It never reimplements task execution or scoring. |

Harbor already supports separate verification, multi-container environments and service-specific artifacts. Terminal-Bench-Science's `protein-active-learning` task provides a concrete precedent: a terminal agent interacts with an assay service, and a separate verifier consumes authoritative service artifacts. Its verifier combines scientific gates into a binary result. The fork should adopt this pattern for independently authored training families. [H01] [H02] [B03]

### 1.3 What “follow Terminal-Bench-Science” means

Adopt its task layout, scientific grounding, explicit deliverables, expert and technical review, reference-solution checks, no-op checks, isolated verification and binary completion criteria. Use a project namespace such as `scitmax/<instance-slug>`.

The current benchmark has submission policies that differ from the user's requested training setting: an eight-hour agent allowance, public agent networking and its own publication namespace. SciTMax deliberately specifies shorter attempts and restricted scientific-service access. It is Harbor-compatible and follows the task structure; it does not claim that its generated corpus automatically meets every upstream submission rule or is an official benchmark release. [B01] [B02]

Keep the benchmark's existing tasks out of the training corpus. Its repository explicitly marks benchmark content for exclusion from training. Learning from its architecture does not require copying its instructions, solutions, fixtures or hidden test cases. Source-dataset overlap also needs tracking; different prompts do not remove exposure to the same measured outcomes. [B05]

### 1.4 Evidence modes

| Mode | Result source | What success can establish | Limit |
| --- | --- | --- | --- |
| `measured_replay` | Recorded result for an exact candidate–assay–context key | Successful investigation of a historical measured action space | No measurement for an unsupported new candidate or condition |
| `simulation` | Pinned statistical, kinetic or mechanistic simulator | Success under declared model assumptions and evaluated scenarios | The simulator's assumptions bound the claim |
| `surrogate` | Frozen predictive model or computational score | Success against that evaluator | Prediction error and exploitation remain possible |
| `prospective_measurement` | New physical experiment with provenance | Newly observed experimental outcome | Requires actual execution, quality control and operational authorisation |

Every observation retains its mode. Caching changes latency, not evidential status. Report these tracks separately.

### 1.5 First release

Implement one complete enzyme replay family and one experimental-design simulator first, then extend the same Harbor contracts to protein, compounds, targets and trial design. A five-domain release requires at least one reviewed, operational family per domain; a long list of prompt templates is insufficient.

Prefer IRED or another reviewed, nonoverlapping enzyme campaign for the first training pack if independent evaluation on the existing Terminal-Bench-Science amylase task is intended. Its source is the AMY_BACSU amylase campaign also represented in FLIP2. Training on that campaign makes the corresponding benchmark task exposed even when different rows or wording are used. [B04]

Novel sequence/molecule proposals belong to a separately reported surrogate track until a compatible measured or prospective evaluator exists. Clinical tasks remain computational design and analysis tasks.

## 2. What changes in TMax

### 2.1 Existing generator and why a fork needs more than new domains

The inspected TMax generator samples a task narrative and privileged `truth`, generates tests, constructs an Apptainer definition and performs build checks. It already includes `scientific_computing` in its taxonomy. Its own generation code acknowledges that text-generated truth and tests can contain incorrect derived quantities. Adding biology and chemistry labels would not create reliable scientific ground truth, experimental budgets or independent verification. [R02] [R03] [R07]

The useful inheritance is the machinery for sampling, batching, checkpoints, teacher attempts, task filtering and terminal-agent training. The scientific branch replaces free-form truth generation with a dataset-grounded family compiler, and emits Harbor tasks directly.

### 2.2 Concrete change map

Paths are relative to the TMax repository. “Bypass” means leave the legacy path available for its existing corpus, while making the new scientific entry point independent of it.

| Existing location | Treatment in the scientific fork | Required change |
| --- | --- | --- |
| `rl_data/generator/task_template_gen.py` | Reuse sampling ideas; replace scientific branch | Select an eligible reviewed family and valid parameter tuple before producing text. Do not sample arbitrary incompatible scientific axes. |
| `rl_data/generate_tasks.py` | Add a family-compiler entry point | Preserve batching/resume patterns; replace text-truth → generated-test → Apptainer ordering with dataset → instance → verifier/reference admission → Harbor package. |
| `rl_data/generator/fixture_gen.py` | Replace for science | Typed source adapters, strict public/private views, content hashes and stable seeds. |
| `initial_state_test_gen.py` and `completion_test_gen.py` | Bypass generated scientific answer keys | Generate configuration checks from manifests; instantiate reviewed binary predicates and scientific negative cases. |
| `apptainer_def_gen.py` and scientific image routing | Bypass for the pilot | Build pinned Harbor Docker/Compose agent, lab and verifier environments. Select a different Harbor backend only after its required features pass conformance tests. |
| `rl_data/generator/sample_solutions.py` and `vanillux_solver.py` | Route attempts through Harbor | Reference, teacher, baseline and adversarial attempts all use the exact compiled task. |
| `Vanillux2Agent/` | Candidate reuse point | Audit the existing Harbor agent against the newly pinned Harbor API. Prefer a supported built-in Harbor agent where it provides the required rollout data. [R24] |
| `rl_data/verify/` | Extend scientific admission | Add family-level review, dataset checks, oracle/no-op runs, semantic negative tests, leakage checks and feedback-value ablations. |
| `rl_data/scripts/analyze/convert_to_harbor.py` | Retire from the science path | Harbor is the source format; no lossy conversion after generation. |
| `training/open-instruct/scripts/data/convert_tmax_tasks.py` | Replace science input with task references | Training rows reference immutable Harbor tasks and sampling groups, rather than embedding a second executable task definition. |
| `training/open-instruct/open_instruct/environments/swerl_vanillux_sandbox.py` | Do not create a scientific clone | Science rollouts run as Harbor trials. No `ScientificSandboxEnv` or duplicate reset/step/grading implementation. |
| Open Instruct rollout/data-loading integration | Optional learner bridge | Launch Harbor trials; consume validated binary rewards, token IDs/log probabilities, masks, policy versions and grouping metadata. Weight updates remain in the learner. |
| `rl_data/upload_to_hf.py` | Optional catalog/trajectory export | Export only allowlisted metadata and approved training assets. The Harbor task repository/manifest remains canonical. |
| Analysis and launch configuration | Add family-aware jobs | Track binary success, invalid infrastructure attempts, task lineage, exposure, scientific metrics, experimental cost and independent campaign counts. |

Relevant upstream interfaces and limitations are documented in [R02]–[R23]. The inspected TMax lockfile pins an older Harbor dependency; do not assume its existing agent or converter is compatible with the Harbor features selected here. Pin and test the chosen Harbor revision explicitly. [R25]

### 2.3 New modules

| Proposed path | Responsibility |
| --- | --- |
| `rl_data/science/schemas/` | Family, dataset, instance, observation and evaluation schemas |
| `rl_data/science/datasets/` | Adapters, provenance, identity/unit normalisation and eligibility reports |
| `rl_data/science/splits/` | Campaign/entity grouping, dataset partitions and benchmark exposure registry |
| `rl_data/science/families/` | Reviewed specifications, parameter bounds, rendering templates and reference policies |
| `rl_data/science/compiler.py` | Deterministic instance construction and direct Harbor packaging |
| `rl_data/science/lab/` | Task-local replay/simulation service, CLI, transactions, budgets and sealed evidence |
| `rl_data/science/verifiers/` | Maintained binary scientific predicates and diagnostic metrics |
| `rl_data/science/admission/` | Harbor job generation, reference/no-op/adversarial checks and family admission |
| `rl_data/science/catalog/` | Immutable task manifests, dataset membership and family-balanced sampling |
| `training/harbor_bridge/` | Harbor rollout orchestration and conversion to the selected learner's batch format |
| `tests/science/` | Contract, source, verifier, family and runtime integration tests |

These are proposed modules, not additions already present upstream. Their runtime components execute inside Harbor environments or consume Harbor results. They do not form a second environment framework.

### 2.4 Inherited details worth correcting

The old generator's metadata whitelists can drop new fields, current publication paths can include privileged truth/tests, some converter settings are hardcoded, and fixture seeding includes process-dependent Python hashing. Avoid these paths in the new compiler; retain explicit schema validation, allowlisted exports, content-derived seeds and final-package checks. [R02] [R06] [R14] [R15]

Binary rewards do not require a new RL loss. The inspected learner already consumes numeric terminal rewards; the design change is to enforce a strict binary scientific acceptance contract and preserve Harbor's reward validity through the learner bridge. [R09] [R10] [R11]

## 3. Harbor architecture and task structure

### 3.1 Compile a family into standard tasks

`FamilySpec + dataset snapshot + parameter tuple + partition assignment` deterministically produces one immutable Harbor task directory. A catalog contains many such tasks. Harbor Jobs execute the catalog; each Trial is one agent attempt with fresh mutable state.

The family is an authoring abstraction. Harbor sees concrete tasks with resolved data, instructions, budgets and verifiers. Generating a new task does not require adding a new Harbor environment class.

`tasks/<domain>/<field>/<instance-slug>/` follows the Terminal-Bench-Science organization. For example:

`tasks/life-sciences/biology/enzyme-activity-f001-a73c/`

| Task-relative path | Contents | Visibility and purpose |
| --- | --- | --- |
| `instruction.md` | Scientific objective, available evidence/actions, constraints, required outputs and deadline | Agent-facing; fully resolved for this instance |
| `task.toml` | Harbor configuration, artifacts, metadata, resources and verifier mode | Harbor orchestration; recognized fields only |
| `environment/Dockerfile` | Agent workspace and installed CPU tools | Agent image contains public inputs only |
| `environment/docker-compose.yaml` | `main` agent service and optional `lab` sidecar | Harbor manages both within the trial |
| `environment/lab/` | Lab-service build context and allowed replay/simulator assets | Service image only; never copied into the agent image |
| `environment/public/` | Candidates, initial evidence, cached public features and context | Materialized under `/app` in the agent image |
| `solution/solve.sh` | Fair reference strategy using permitted evidence and actions | Oracle agent; unavailable to evaluated agents |
| `tests/Dockerfile` | Dedicated verifier image with pinned dependencies and grading assets | Separate verifier environment |
| `tests/test.sh` | Entry point that invokes the grader and writes binary reward | Executed by Harbor |
| `tests/test_outputs.py` or `tests/grade.py` | Maintained checks and diagnostic computations | Trusted verifier only; pytest is optional |
| `README.md` | Task card describing difficulty, reference method and verification | Follow upstream task-card conventions |
| `authoring/instance.json` | Family/version, source hashes, parameter tuple, partition and compiler lineage | Author/reviewer metadata; not agent input |
| `authoring/README.md` | Provenance, reproduction, admission evidence and limitations | Author/reviewer materials |
| `NOTICE` or `*_LICENSE.md` | Required source attribution and terms | Preserve required attribution without leaking outcome fields |

Terminal-Bench-Science distinguishes author-side code from environment, solution and verifier contents. Follow that separation. Extra family manifests belong in the authoring layer or catalog, not invented top-level `task.toml` fields. Harbor's separate verifier must have its dependencies and tests baked into the dedicated verifier image when that image/build path is selected. [B01] [H01]

### 3.2 Execution and trust boundaries

```mermaid
flowchart TD
    A["Reviewed family and data snapshot"] --> B["Family compiler"]
    B --> C["Immutable Harbor task catalog"]
    C --> D["Harbor Job and Trial"]
    D --> E["Agent service"]
    D --> F["Lab sidecar"]
    E -->|"Committed experiment requests"| F
    F -->|"Permitted observations"| E
    E --> G["Declared submission artifacts"]
    F --> H["Sealed authoritative ledger"]
    G --> I["Separate Harbor verifier"]
    H --> I
    I --> J["Binary reward and diagnostics"]
    J --> K["Evaluation reports or RL learner"]
```

The lab sidecar owns hidden query outcomes, experiment eligibility, costs, rounds and result visibility. The verifier owns final acceptance and nonqueryable audit labels. The agent owns its workspace and submitted files. No agent-written ledger, score or remaining-budget file is authoritative.

Prefer static final predictions and a bounded design JSON schema in v1. A separate verifier is an isolation boundary only if it treats submissions as untrusted data. Executing arbitrary submitted Python or loading untrusted pickle files next to hidden labels would undermine that boundary.

### 3.3 Finalization through native Harbor facilities

Declare each agent output as an artifact and declare the ledger with its source `service = "lab"`. Harbor can run `[[verifier.collect]]` commands in a named service before collecting artifacts. Use this for an idempotent service-side freeze/export command. The task's agent cannot invoke a privileged state-editing method or manufacture the service-origin artifact. [H02] [H03]

At finalization:

1. The agent may call `finish` to bind submission hashes and close experiment acquisition.
2. After the agent phase, Harbor collects the declared main-container submissions.
3. Harbor attempts to stop `main`, invokes the trusted lab freeze/export hook, and collects the sealed service ledger/receipt bound to the task, episode nonce, data snapshot and service version.
4. The separate verifier checks identity, closure, health, hashes and scientific predicates; Harbor records the binary reward, TrialResult and diagnostics. [H12]

The current Harbor implementation attempts to stop the agent service before final sidecar collection, but stop/collect-hook failures can be logged without immediately aborting the trial. Therefore the verifier must require the finalized service receipt and a complete ledger, and distinguish missing trusted collection evidence from malformed agent submissions. A snapshot must never silently be treated as complete because a file exists. Freeze must reject subsequent requests even if an agent process remains alive. [H03]

All services export into a shared host artifact tree rather than automatically receiving separate service namespaces. Harbor can warn and keep an earlier claim when paths collide; the compiler must reject these conflicts before execution. [H14]

Artifact sanitization is helpful but contents remain untrusted. Reserve disjoint artifact paths for agent outputs and trusted service state, reject duplicate destinations and oversized or malformed records, and ensure automatic publish-directory uploads cannot overwrite verifier code, labels or service receipts. The final verifier must consume only the configured trusted paths. [H01] [H14]

### 3.4 Network and state isolation

Use a task-private internal network linking `main` and `lab` for the pilot. No public internet is needed during task attempts; datasets, documentation, packages and feature caches are prepared beforehand. The verifier runs with `network_mode = "no-network"`.

Audit the Compose configuration as well as `task.toml`. At the inspected Harbor revision, explicit Compose `networks` or `network_mode` settings can bypass its generated network overlay. Do not attach the agent to a default/public network accidentally or assume a TOML policy overrides explicit Compose networking. Backend conformance tests must verify the actual connectivity. [H04]

Every Trial receives fresh service state and a unique episode nonce. Sibling RL attempts share an immutable scenario but never budgets or revealed results. Avoid globally named containers, host ports and persistent shared mutable volumes that collide across parallel trials.

### 3.5 Boundary with model training

Harbor is the execution framework; the learner is a consumer. Use the same task directories and verifier for teacher attempts, training rollouts and evaluation.

An existing Harbor agent may be sufficient. The current Terminus2 implementation has an option to collect rollout details; a custom Harbor `BaseAgent` remains available if exact TMax interaction semantics require it. Agent integration must supply the token-level records the learner needs. Harbor does not, by itself, implement every model-weight optimiser. [H05] [H06]

## 4. Family, instance and scientific data contracts

### 4.1 Three levels of identity

| Identity | Meaning | Changes when |
| --- | --- | --- |
| `family_id + family_version` | Reviewed scientific question, parameter space, tools, reference method and acceptance rules | Scientific semantics, allowed variation or verifier logic changes |
| `instance_id` | A concrete immutable Harbor task | Dataset slice, parameter values, public inputs, constraints, budgets or artifacts change |
| Harbor trial ID and episode nonce | One attempt at the instance | A new agent attempt starts, including retries and sibling rollouts |

Repeated attempts are not new instances. Prompt paraphrases are not independent scientific scenarios. A seed change is a new stochastic realization, not necessarily a new scientific campaign.

### 4.2 Family specification

The following is a proposed authoring schema, separate from Harbor's `task.toml`:

```yaml
schema_version: scitmax.family.v1
family_id: enzyme_activity_campaign
family_version: 1.0.0
harbor_profile: scientific_cpu_binary_v1
domain: life-sciences
field: biology
science_domain: enzyme_design
evidence_mode: measured_replay
dataset_requirements:
  observation_kind: historical_measurement
  required_fields:
    - canonical_sequence
    - assay_id
    - endpoint_id
    - measured_value
    - source_campaign_id
  eligible_pack_refs: [ired_reviewed_snapshot]
parameters:
  initial_evidence_count: [24, 32, 40]
  experimental_budget: [16, 24]
  max_batch_size: [4]
  mutation_regime: [within_background]
  recommendation_count: [3]
  difficulty_band: [foundation, standard, challenge]
constraints:
  candidate_space: recorded_candidate_assay_pairs
  reserve_nonqueryable_audit_panel: true
  require_acquired_evidence_for_recommendation: true
  outer_split_unit: source_campaign_and_sequence_group
compiler:
  adapter: reviewed_sequence_activity_adapter_v1
  renderer: enzyme_campaign_instruction_v1
  verifier: measured_campaign_binary_v1
  reference_policy: cpu_sequence_acquisition_v1
success_contract:
  reward_values: [0, 1]
  rule: all_required_predicates
  required_predicates:
    - valid_submission
    - valid_experiment_ledger
    - budget_and_rounds_respected
    - required_number_of_distinct_confirmed_hits
    - declared_diversity_constraints
  audit_prediction_gate: optional_per_reviewed_family_variant
```

These parameter values are illustrative candidates, not evidence that every source supports every combination. Family admission verifies eligibility, dependencies and coupled constraints. For example, budget 16 and batch size 4 imply at most four full acquisition rounds; an instance cannot advertise six mandatory full batches.

The scientific family may maintain several reviewed task variants, such as confirmed discovery or held-out prediction. Each variant has explicit outputs and pass predicates. Do not silently add a prediction gate to a discovery-only task.

### 4.3 Instance specification

The compiler resolves a concrete public specification:

```yaml
schema_version: scitmax.instance.v1
instance_id: enzyme-activity-f001-a73c
family_id: enzyme_activity_campaign
family_version: 1.0.0
science_domain: enzyme_design
evidence_mode: measured_replay
dataset_snapshot_ref: ired_reviewed_snapshot
scenario_ref: ired_campaign_slice_a73c
public_inputs:
  candidates: /app/data/candidates.parquet
  initial_observations: /app/data/initial_observations.parquet
  assay_context: /app/docs/assay_context.json
objective:
  kind: confirmed_hit_selection
  endpoint_ref: source_defined_activity_endpoint
  direction: maximise
  recommendation_count: 3
  hit_threshold_ref: resolved_public_threshold
experiment_budget:
  units: 24
  max_rounds: 6
  max_batch_size: 4
  repeat_policy: same_record_no_new_information
outputs:
  submission: /app/output/submission.json
  analysis: /app/output/analysis.py
  report: /app/output/report.md
reward:
  type: binary
  pass_rule: all_required_predicates
resource_profile: scientific_cpu_binary_v1
```

`hit_threshold_ref` and other symbolic references are resolved to explicit definitions and numbers before release. No unresolved reference reaches the agent. The public contract states threshold units, direction, accepted ties/tolerances, evidence requirements and diversity rules. A threshold may be hidden only where an explicitly reviewed task design requires it; the default is a public scientific objective with hidden outcomes.

Keep private source keys, audit labels, scenario parameters and service credentials outside the public specification. Static task files do not contain a mutable trial identity.

### 4.4 Required internal artifacts

| Contract | Essential content |
| --- | --- |
| `DatasetManifest` | Source release, file checksums, terms, transformations, quality flags, independent campaign IDs |
| `FamilySpec` | Scientific semantics, eligibility, bounded parameters, output schemas, reviewed verifier/reference versions |
| `InstanceManifest` | Resolved parameters, source lineage, split, image/build hashes, compiler version and public/private asset hashes |
| `OracleManifest` | Observation mode, supported actions, repeat policy, cache/model provenance and cost rules |
| `ExperimentRequest` | Batch, pre-result predictions, evidence references and idempotency key |
| `Observation` | Value, units, censoring, quality, source kind, context and charged cost |
| `EpisodeLedger` | Immutable commitments, transactions, released observations and finalization receipt |
| `AdmissionReport` | Static checks, Harbor oracle/no-op runs, negative cases, baseline evidence, runtime and review |
| `EvaluationDiagnostics` | Binary predicate outcomes, raw scientific metrics, failure attribution and exact artifact identities |

### 4.5 Canonical scientific observations

Use a long-form measurement table with stable observation/entity IDs, source records, assay and endpoint IDs, construct/organism/cell context, conditions, raw and normalized values, units, censoring relations, quality flags, replicate and batch identities, provenance kind, and outer/inner partition roles.

Separate measurements, entities, public features and action availability. Missing values are not zero. Unknown uncertainty is not zero uncertainty. `IC50 > 10 µM` is a censored result, not an exact `10 µM` measurement. Imported copies of one experiment retain the same scientific-origin identity.

### 4.6 Result contract

Harbor's authoritative reward is the parsed binary verifier output. A separate diagnostic record can contain:

```json
{
  "schema_version": "scitmax.evaluation.v1",
  "instance_id": "enzyme-activity-f001-a73c",
  "family_id": "enzyme_activity_campaign",
  "family_version": "1.0.0",
  "harbor_trial_id": "assigned-by-harbor",
  "status": "scored",
  "reward": 1,
  "predicates": {
    "valid_submission": true,
    "budget_respected": true,
    "confirmed_hits": true,
    "diversity_satisfied": true
  },
  "metrics": {
    "confirmed_hit_count": 3,
    "experimental_units_used": 24
  },
  "observation_kind": "historical_measurement",
  "ledger_digest": "resolved-at-finalization",
  "verifier_version": "measured_campaign_binary_v1"
}
```

This example is illustrative. It is not a Harbor configuration schema or an experimental result. Save it as `/logs/verifier/metrics.json`, not `reward.json`. Missing scientific predicates produce reward `0`. Infrastructure failures produce an invalid/unscored TrialResult and no fabricated scientific score; Section 10 defines the classification.

## 5. Dataset ingestion and evaluation partitions

### 5.1 Ingestion workflow

1. **Register the exact source.** Record release, download date, licence/terms, original experiment/publication and intended permitted uses.
2. **Archive and hash source bytes.** Preserve the original download and a reproducible transformation recipe; upstream updates create a new snapshot.
3. **Normalise identities and units.** Resolve sequences/constructs, chemical representations, gene identifiers or trial records using pinned procedures.
4. **Classify labels.** Separate measured, imputed, simulated and predicted outcomes; retain censoring, quality flags and missing values.
5. **Deduplicate by scientific origin.** Imported copies of one experiment are not independent evidence or new evaluation data.
6. **Create scientific grouping keys and partitions.** Split before narrative generation, feature fitting, reference calibration or training.
7. **Build public features and hidden observation stores.** Check every exported column and metadata field for outcome leakage.
8. **Run dataset-pack eligibility tests.** Validate coverage, outcome variation, feasibility and enough data for the intended task.
9. **Freeze the pack.** Pin data, transformations, feature models, partition rules, baseline configuration and package checksums.

Public access is only one property. Each pack records whether it can be downloaded, redistributed, used for the intended training, and included in a public benchmark. Unresolved rights keep a source out of the default release; they do not justify silently omitting provenance.

### 5.2 Two levels of separation

**Outer partition: generalisation of the agent within or across families.** Divide independent scientific campaigns, assays, studies, families or contexts into training, development and final evaluation. Every prompt paraphrase and episode derived from an underlying campaign remains with that campaign unless an explicitly weaker within-campaign track is being evaluated.

**Inner partition: information available during one investigation.**

| Role | Agent access | Purpose |
| --- | --- | --- |
| Initial evidence | Labels and context are visible | Starting knowledge |
| Query pool | Candidate features visible; results available only through budgeted requests | Adaptive experimental selection |
| Audit panel | Features may be visible; labels never queryable | Independent prediction/calibration assessment |
| Private scenario/reference data | Never visible | Scoring, simulator validation and feasibility checks |

For discovery utility, scoring acquired candidates is legitimate. For predictive generalisation, use the separate audit panel. These are different metrics and must remain distinct in reports.

### 5.3 Domain-specific split rules

| Domain | Grouping required for the stated claim | Frequent leakage route |
| --- | --- | --- |
| Enzyme/protein | Exact sequence, related variants, source assay/campaign; protein family or background for transfer claims | Close variants or the same measurements imported through multiple benchmarks |
| Compounds | Standardised chemical identity, analogue series/scaffold, source assay and chronology where reliable | Salt/tautomer duplicates, near-identical analogues, repeated literature records |
| Targets | Perturbation/gene, study/batch, pathway or gene family and cellular context where appropriate | Same perturbation's cells split across sets; hidden evidence already embedded in an aggregate association score |
| Trials | Trial identifier, arms, amendments, related programme and time of available information | Final results or later protocol amendments included in a supposedly pre-trial context |
| Simulators | Mechanism family and parameter regimes as well as random seeds | Evaluating only a new seed of a mechanism the policy has memorised |

A random row split can support a limited interpolation claim, but must not be reported as evidence of transfer to new proteins, chemical series, targets or trial programmes.

### 5.4 Feature and predictor provenance

Cache keys include canonical entity, source release, feature procedure, model weights/version, preprocessing fit partition, context, and numerical settings. Train supervised predictors only on permitted training evidence. Never cache a full-data supervised predictor and describe its predictions as independent held-out evidence.

Pretrained embeddings may have seen public sequences or structures. Record that limitation and the model's known training provenance. Hiding local labels and blocking network lookup cannot prove absence of pretraining contamination.

Fit normalisation and dimensionality reduction on the permitted training partition unless a task explicitly declares transductive access to all unlabeled candidates. The final audit panel's labels never inform fitting or family-level threshold selection.

### 5.5 Benchmark exposure and family descendants

Assign source groups before creating family instances. All descendants inherit the grouping and exposure restrictions, including paraphrases, alternative budgets, seeds and cached predictors fitted on the source.

Maintain an exposure registry mapping original campaigns/measurements to aggregators and selected evaluation tasks. Exact hashes alone are insufficient when the same data appear with different formatting or identifiers. Use original publication/experiment, canonical entities, assay/context and observation lineage.

The inspected Terminal-Bench-Science active-learning task uses the AMY_BACSU amylase source represented in FLIP2. Reserve the whole campaign if treating that task as independent evaluation; otherwise label it exposed. IRED is a candidate alternative, not automatically certified independent of every other selected benchmark task. Audit the complete evaluation subset before making that claim. [B04]

Within-family evaluation deliberately shares a reviewed scientific workflow. It must still reserve appropriate scientific data or regimes. Hold out entire families separately when claiming transfer to unfamiliar workflows. New seeds of the same simulator and closely overlapping pools support weaker claims and should be labeled accordingly.

## 6. Scientific task families and scaling

### 6.1 Definition of a family

A family shares a scientific decision problem, observation semantics, tools, output schema, maintained verifier and reference strategy. Its instances vary substantive inputs within reviewed bounds. An enzyme acquisition family remains the same family when a new source-supported pool, initial evidence subset or budget changes the required decisions.

Change the family or scientific variant when the question changes—for example, from confirmed activity discovery to predicting an unqueryable panel, or from measured candidate selection to novel-sequence surrogate optimisation. This keeps the meaning of binary success stable.

### 6.2 Initial family catalogue

| Domain/family | Scientific reasoning | Scalable instance variables | Binary success predicate |
| --- | --- | --- | --- |
| Enzyme: `enzyme_activity_campaign` | Mutation effects, uncertainty, exploration and exploitation | Reviewed assay/campaign, allowed mutation class, initial evidence, pool, budget, hit threshold | Required confirmed hits and diversity under the declared budget |
| Enzyme: `kinetic_model_discrimination` | Competing rate models, units, identifiability and informative conditions | Simulator mechanism, parameter regime, noise, condition menu, assay costs | Identifiable model/decision or predictive error bounds met at allowed cost |
| Protein: `protein_stability_campaign` | Stability trade-offs, background dependence and mutation distance | Protein background, eligible variants, evidence, constraints and budget | Required feasible set meets assay-specific measured stability criteria |
| Protein: `protein_property_targeting` | A desired range, uncertainty and distribution shift | Source-supported property, target interval, background and allowed mutations | Required candidates lie in the target interval with supporting evidence |
| Protein: `protein_generalisation_audit` | Leakage, metric meaning and validation design | Dataset groups, introduced pipeline errors and output requirements | Correct group partition, analysis invariants and reproducible outputs |
| Compound: `compound_assay_allocation` | Missing endpoints, assay value, trade-offs and opportunity cost | Chemical series, available endpoints, initial evidence, costs and constraints | Required fully evidenced candidates satisfy endpoint constraints and utility floor |
| Compound: `compound_series_optimisation` | SAR, censoring, assay comparability and structural diversity | Matched assay series, potency/selectivity objective and budget | Feasible source-supported recommendations meet fixed criteria |
| Target: `target_evidence_to_experiment` | Evidence dependence, context, controls and discriminating interventions | Context, candidate perturbations, initial evidence and fixed phenotype | Declared response/prediction criteria plus evidence and context checks |
| Target: `causal_discrimination_simulation` | Distinguishing candidate causal mechanisms | Reviewed mechanism class, confounders, noise and allowed interventions | Identifiable hypothesis/decision recovered within the experimental budget |
| Trial: `trial_design_operating_characteristics` | Estimands, false positives, power and efficient design | Endpoint model, nuisance scenarios, design menu, recruitment/dropout and ceilings | All prespecified validity, power/precision and resource bounds met |
| Trial: `trial_assumption_stress_test` | Misspecification, heterogeneity and robust design | Scenario envelope, adaptation constraints and permitted development queries | Final design or defined no-go decision meets every required scenario predicate |

The table describes candidate families, not a claim that all can be generated immediately. Dataset eligibility and scientific review determine which become operational.

### 6.3 Valid variation and invalid expansion

| Variation | Conditions for admission |
| --- | --- |
| A new campaign, assay, protein background or chemical series | Source supports the same family semantics and units/context are resolved |
| A new initial evidence/query/audit partition | Split rules hold, labels remain correctly hidden, and feasibility/reference checks pass |
| Different experimental budgets or costs | Publicly declared, scientifically meaningful and still feasible |
| Different constraints or target intervals | Supported by the source endpoint and calibrated within the reviewed family |
| Different simulated mechanisms/parameters | Explicitly simulated; identifiable and within the reviewed model envelope |
| Alternative wording | May improve linguistic robustness; counted as a prompt variant, not new scientific evidence |
| New sequence, molecule, pH, substrate or cell context absent from a replay source | Unsupported in measured replay; requires a separate declared simulator/surrogate or new measurement |
| Repeated sampling from the same assay | Useful training episodes; not independent campaigns for statistical claims |

Do not form a blind Cartesian product. A parameter dependency validator rejects incompatible combinations before packaging. Examples: a stability source cannot verify catalytic efficiency, an incomplete ADME matrix cannot always supply a fully observed Pareto set, and a single stored mean cannot supply independent replicate noise.

### 6.4 Mechanism for large-scale generation

For each reviewed family:

1. Enumerate eligible scientific source groups and reserve train/development/evaluation roles.
2. Define admissible parameter ranges and constraints, including minimal pool sizes and evidence coverage.
3. Sample a source group and parameter tuple using a stable seed.
4. Build public initial evidence, a budgeted query pool and any nonqueryable audit panel.
5. Instantiate the family verifier and a reference strategy under the same permitted information.
6. Calibrate or select a predeclared difficulty band using training/development evidence.
7. Compile a complete standalone Harbor task and execute admission jobs.
8. Record acceptance/rejection and lineage; deduplicate equivalent scientific instances.

The initial target can be tens of admitted instances per family. Scaling to hundreds or thousands is justified only if data coverage, meaningful variation and validation throughput support it. No fixed corpus-size promise follows from one source table.

A family/version plus immutable source snapshot, parameter tuple and partition assignment determines an instance content hash. The task's public name can include a short digest; manifests retain the full hash. Resume generation from hashes and stage records, rather than silently regenerating different tasks under the same name.

### 6.5 Count scale honestly

Report at least five separate quantities: reviewed families, independent source campaigns, distinct scientific instances, prompt variants, and completed trial attempts. Also report overlap between candidate pools and source observations.

For example, 20 initial-evidence selections × 5 budgets × 10 seeds gives 1,000 parameter combinations before eligibility and duplicate filtering. It does not create 1,000 independent enzyme experiments. This arithmetic illustrates generation capacity, not an expected accepted-task count.

### 6.6 Scientific knowledge and difficulty

Encode scientific knowledge in schemas, eligibility, predicates, reference analyses and adversarial cases:

- **Enzymes:** activity versus specificity/stability/expression; assay conditions and cofactors; epistasis; kinetic identifiability.
- **Proteins:** stability versus binding/function; mutation distance and background; assay direction; transfer limitations.
- **Compounds:** binding versus functional activity/developability; stereochemistry; censoring; target confidence; endpoint-specific desirability.
- **Targets:** association versus intervention and efficacy; dependent evidence; context and controls; discriminating perturbations.
- **Trials:** estimand and endpoint; false positives/multiplicity; predeclared adaptation; power/precision; missingness and sensitivity.

Difficulty varies through evidence scarcity, candidate-space structure, budgets, batch constraints, noise, objective conflict, distribution shift and the need to resolve competing explanations. Binary rewards remain unchanged: an easier task has a different declared scenario or acceptance target, not a fractional reward.

## 7. Public dataset starting set

### 7.1 Recommended packs

The table identifies feasible starting sources, not prevalidated turnkey tasks. Every adapter must pass the ingestion and task-family gates before release.

| Pack | Source and available evidence | First tasks | Data/access notes |
| --- | --- | --- | --- |
| `enzyme_flip2` | Reviewed FLIP2 IRED or other eligible sequence/activity campaign; Amylase conditional on the exposure policy | Adaptive variant selection and activity generalisation | Record exact original-source and redistribution terms. Reserve AMY_BACSU when using the overlapping benchmark task for independent evaluation. [D01] [B04] |
| `protein_flip2` | FLIP2 Hydro stability and Rhomax spectral measurements | Stability campaigns and target-property selection | Different backgrounds and split types support explicit transfer tasks; do not merge their target scales. [D01] [D02] |
| `protein_dms` | Selected ProteinGym assay-level mutation-effect measurements | Additional stability/function prediction and selection | Use a reviewed benign assay subset; maintain phenotype interpretation and source provenance. Repository licensing is documented, but selected assay provenance still belongs in the manifest. [D03] |
| `enzyme_kinetics` | SABIO-RK kinetic models, parameters and experimental context | Unit-aware kinetics analysis and simulator parameterisation | This is a kinetics resource, not a complete sequence-design landscape. Freeze export schema and terms for the selected records. [D04] |
| `compound_biogen_adme` | Polaris Biogen ADME: microsomal stability, protein binding, efflux and solubility endpoints | Multi-assay budget allocation and constrained candidate selection | Dataset page states CC-BY-4.0; endpoint coverage is incomplete. Pin the exact curated artefact and transformation. [D05] |
| `compound_assay_series` | Curated ChEMBL or BindingDB target-specific assay series | Potency/selectivity analysis and series optimisation where matched measurements exist | ChEMBL states CC BY-SA 3.0. BindingDB has source-dependent terms, including ChEMBL imports. Keep record-level provenance. [D06] [D07] [D08] |
| `target_context_and_perturbation` | Open Targets evidence snapshot plus independent Replogle Perturb-seq outcomes | Evidence-guided perturbation selection and cellular-phenotype prediction | Open Targets data are marked CC0; the author-uploaded Perturb-seq record specifies CC BY 4.0 and versioned files. [D10] [D11] [D12] |
| `trial_simulation` | Dated ClinicalTrials.gov/AACT context plus an independently specified statistical simulator | Trial operating-characteristic design and assumption stress tests | Registry terms apply; AACT currently describes account-based access to downloads. Clinical tasks need no patient-level data in v1. [D14] [D15] [D16] |

TDC ADMET is a useful additional prediction and calibration source. Its benchmark defines endpoint-specific metrics and scaffold splits. Reuse those splits for claims of standard benchmark performance; name any new adaptive-experiment partition as a separate SciTMax task. [D09]

DepMap is a possible later target-discovery source, not a required v1 dependency. Current staff guidance describes changed commercial-use conditions for newly generated data; the exact release and intended-use terms need confirmation before inclusion. This avoids relying on older blanket licensing assumptions. [D20]

### 7.2 Source-specific implementation rules

**Rights and overlap:** Code licences and data licences can differ. The inspected amylase provenance distinguishes MIT software from CC BY 4.0 materials/data; do not infer data rights from a repository's code licence. Source-specific review takes precedence over broad aggregator summaries. [B04]

**FLIP2:** processed CSVs contain both target values and partition information. A row with `set=train` can still be held out through `validation=True`. The source also describes FASTA metadata carrying targets. Produce fresh public files from an allowlist; do not copy raw labelled archives or headers into a sandbox. [D01] [D02]

**ProteinGym:** keep one assay's phenotype and standardisation explicit. A standardised “fitness” direction does not mean the measurement is always catalytic activity, affinity, stability, or a clinical outcome. [D03]

**Chemistry:** preserve assay type, target assignment, concentration relation, units and quality flags. ChEMBL's assay-to-target confidence has a specific curation meaning. Mapping concentration endpoints to a negative-log scale does not make their underlying biological experiments interchangeable. [D06]

**Biogen ADME:** use its endpoint definitions and transforms as supplied. Do not assume that greater protein binding, greater efflux, or greater clearance is universally desirable. Define a task-specific desirability function and scientific context; missing endpoint measurements remain missing. [D05]

**Open Targets:** its association scores aggregate heterogeneous evidence using heuristics. Use evidence records and provenance as scientific context. A high association score is not a calibrated probability of therapeutic success. [D10] [D13]

**Perturb-seq:** preprocess small pseudobulk or pathway-summary fixtures offline. Preserve the cellular context and sampling time. A perturbation-induced expression change is evidence about that measured cellular system, not a demonstrated clinical benefit. The versioned source contains both pseudobulk and much larger single-cell files. [D12]

**ClinicalTrials.gov/AACT:** use historical versions appropriate to the information available at the design cutoff. The registry provides study-level information and aggregate results, not general individual-participant outcome tables. Simulation assumptions must supply any individual-level distributions needed by a task. [D14] [D15]

### 7.3 Eligibility report for each pack

Before generation, each pack produces a machine-readable and human-readable report covering:

- Number of independent experiments/campaigns and their grouping keys.
- Number of entities and supported candidate–assay–context queries.
- Observed, missing, imputed and censored value counts.
- Outcome variation, positive-hit prevalence and replicate availability.
- Assay units, transformations and available context metadata.
- Exact duplicate and near-duplicate rates across proposed outer splits.
- Public feature lineage and supervised-model fitting restrictions.
- Feasible examples, reference-policy performance and runtime.
- Source terms, attribution requirements and permitted export mode.

Reject a family–pack combination when its scientific claim needs unavailable information. For instance, a dataset with only an averaged assay result cannot supply a measured replicate-noise distribution.

## 8. Experiment broker and lab interface

### 8.1 Agent-facing interface

Run the scientific service as a Harbor-managed lab sidecar. Keep the policy tool set as main-container bash. Install a small `science-lab` CLI that submits structured requests to the broker. All command names below are proposed:

```bash
science-lab describe
science-lab budget
science-lab commit --file /app/plans/round_01.json
science-lab run --commit-id commit_7f31
science-lab results --commit-id commit_7f31 --output /app/results/round_01.json
science-lab history --output /app/results/history.json
science-lab finish --submission /app/output/submission.json
```

In this illustration, `commit_7f31` is the broker-returned commit identifier; it is distinct from the client idempotency key `round_01`. The CLI is a convenience client. Editing it, calling HTTP directly, or modifying local files must not change eligibility, budgets, hidden results, or scoring. Those checks run server-side.

`finish` commits the declared submission paths/types and client-computed content hashes to the lab and atomically closes experiment access. It does not read arbitrary main-container paths from the service. In the replay pilot it rejects finalization while an accepted batch is unresolved.

Harbor collects main artifacts and then invokes the trusted lab freeze/export hook before collecting service artifacts. The verifier recomputes the hashes of the transferred submission and checks the sealed receipt. A healthy receipt plus a missing/changed agent submission is a valid task failure. Repeated finalization returns the same closed state.

If the agent never calls `finish`, the host-controlled collection hook still closes the episode and records incomplete submission/round status. An unexecuted accepted batch is recorded as incomplete/cancelled according to the public cost rule; it is not fabricated as a completed measurement. A healthy incomplete investigation receives `0`. Failure to obtain a valid trusted snapshot is an infrastructure failure.

The administrative freeze command is available only to Harbor's host-side service execution. It must not be an agent-reachable API that can rewrite ledgers or declare itself healthy.

### 8.2 Request contract

Illustrative request for a finite replay task:

```json
{
  "schema_version": "scitmax.experiment.v1",
  "idempotency_key": "round_01",
  "hypothesis": {
    "id": "H1",
    "claim": "The fitted additive model remains useful for this allowed mutation class.",
    "alternative": "Its predicted gains do not transfer to that mutation class.",
    "evidence_ids": ["initial_obs_04", "initial_obs_18"],
    "decision_if_supported": "Allocate the next batch to this class.",
    "decision_if_refuted": "Broaden sampling and revise the interaction model."
  },
  "experiments": [
    {
      "candidate_id": "candidate_031",
      "assay_id": "activity_assay_01",
      "condition_id": "source_condition",
      "replicate_id": "recorded_measurement",
      "prediction": {
        "event_id": "exceeds_task_threshold",
        "probability": 0.65
      }
    }
  ]
}
```

A predeclared event such as `exceeds_task_threshold` is defined in the public task contract. An agent cannot choose a trivial event after seeing a result and count it as a successful forecast.

The broker stores the request and evidence references before returning results. It validates data types, candidate/assay compatibility, condition availability, batch size, total cost and prediction ranges. A request's concise scientific rationale is retained for audit but does not automatically receive numerical reward.

### 8.3 Atomic batch semantics

For a batch experiment:

1. Validate the entire batch.
2. Seal the request and all predictions, assigning an authoritative commit ID and round number.
3. Reserve the full declared cost in one transaction.
4. Idempotently dispatch and resolve every permitted observation.
5. Release the batch results together.

The `commit` transaction performs steps 1–3 atomically. `run` dispatches that immutable commit and never charges again; `results` is read-only. `max_rounds` counts accepted batch commits, including accepted single-candidate batches. The pilot permits only one unresolved round per episode. Retrying, polling or supplying the same client round label cannot reset the round count.

The agent cannot inspect one result and substitute another candidate within the same batch. Four separately committed single-candidate requests consume four rounds, rather than impersonating one four-candidate batch. Concurrent processes in its sandbox share the same authoritative budget and round counter.

The first release should use all-or-nothing acceptance for invalid batches. Later adapters may support partial completion, but must state the cost/refund and result-visibility rules explicitly.

### 8.4 Request states

```mermaid
stateDiagram-v2
    [*] --> Proposed
    Proposed --> Rejected: Invalid or unsupported
    Proposed --> Committed: Valid request and reserved budget
    Committed --> Completed: Replay or computation succeeds
    Committed --> Queued: Asynchronous adapter
    Queued --> Running
    Running --> Completed
    Running --> FailedMeasurement
    Running --> InfrastructureError
    Completed --> Released
    FailedMeasurement --> Released
    InfrastructureError --> RetryOrRefund
    Released --> [*]
    Rejected --> [*]
    RetryOrRefund --> [*]
```

`FailedMeasurement` means the declared experiment was attempted and returned a scientifically meaningful failure/quality status under that backend. It differs from a missing file, service outage, or corrupt cache. Replay tasks should only expose a historical failed-measurement state if the source records it; artificial failures belong to a labelled simulator.

### 8.5 Repeat, cache, and missing-data rules

| Situation | Required behaviour |
| --- | --- |
| Same idempotency key and identical payload | Return the same transaction/result; no new budget charge |
| Same key with different payload | Reject; never reinterpret a committed request |
| Same historical measurement requested again | Return the previously acquired result with no new information; declare its repeat cost policy publicly |
| Genuine additional source replicate | Treat as a distinct available measurement with its own cost and identity |
| Simulated replicate | Generate from the declared noise model using a stable replicate identity; label as simulated |
| Warm shared compute cache | Charge the normal scientific action cost; cache warmth is not an experimental advantage |
| Missing historical candidate–endpoint pair | Return unsupported/unavailable; do not treat as a negative result or silently substitute a prediction |
| Unsupported new candidate | Reject in measured mode; route only through an explicitly requested compatible surrogate mode |
| Unavailable cache/model for a supported action | Infrastructure failure, not scientific failure |

Make replay availability visible in the candidate/action catalogue so the agent is not punished for discovering hidden dataset omissions. A study's missingness pattern can itself be biased; report that limitation and do not claim it models a fully general laboratory.

### 8.6 Harbor trial isolation and persistence

Create a fresh lab service state directory and opaque episode nonce for every Harbor Trial. Map the nonce to the Harbor trial ID in trusted rollout metadata. Bind instance ID, dataset snapshot, scenario, service version and budget to the ledger.

A task-local transactional SQLite database is sufficient for the replay pilot, including parallel Harbor trials because each has its own isolated sidecar. Enforce unique `(episode_nonce, idempotency_key)` entries, atomic budget reservation and ordered events. Use a shared transactional service only when a later real-lab deployment actually needs cross-host campaign persistence.

Do not mount one mutable state directory into multiple sibling trials. A retry gets fresh trial state for the same immutable scenario, with retry lineage preserved. Resume only when the policy/scenario and exact ledger identity are deliberately preserved; cleanup or cancellation must close service access.

For matched sibling comparisons, derive simulated outcomes from stable scenario, candidate, assay, context and replicate identities, rather than request order or wall time. Every policy then faces the same experimental world with independent access budgets.

### 8.7 API constraints

Expose only supported scientific actions, budget/status, results, history and final commitment. Do not expose arbitrary file reads, SQL, shell execution, unrestricted URLs or administrative model-loading endpoints.

The public contract defines maximum request count, accepted batch size, rounds, per-action cost, deadline and payload size. Invalid requests reveal no hidden outcomes and cannot be used for unlimited probing. Ledger timestamps and deadlines are service-controlled; agent clocks are not authoritative.

## 9. Making scientific reasoning necessary

### 9.1 Observable commitments

Require compact, inspectable artefacts:

| Artefact | Why it is useful | What can be checked |
| --- | --- | --- |
| Initial hypothesis and alternatives | Identifies the scientific question | Compatibility with supplied evidence and the task's defined hypothesis space |
| Predictions before result release | Makes claims falsifiable | Prediction metrics and any declared binary audit-panel gate |
| Batch-selection record | Exposes experimental priorities | Constraints, costs, informative choices and opportunity cost |
| Model/analysis update | Links new evidence to later action | Reproducibility, data actually available at that time and changed predictions |
| Final recommendation with evidence IDs | Makes the conclusion auditable | Every claimed measurement exists in the episode ledger |
| Limitations and stop/go decision | Supports uncertainty-aware behaviour | Family-specific evidence thresholds and decision loss |

Do not demand or grade hidden chain-of-thought. The required outputs are concise scientific claims, predictions, methods, and evidence that a collaborator could inspect.

### 9.2 Task admission tests for reasoning

A task receives the `adaptive_reasoning` label only after it passes appropriate behavioural tests:

1. **Feedback matters.** A competent adaptive reference policy should improve on the same reference with observations withheld, at matched budgets, across an adequate scenario suite.
2. **The initial answer is not sufficient.** A policy that only ranks the public initial data should leave meaningful avoidable regret or uncertainty.
3. **Different observations can rationally change decisions.** Simulated scenario pairs can test this directly. Historical replay can compare distinct legitimate source campaigns or evidence subsets; never fabricate a different “measured” outcome.
4. **Negative outcomes have value.** Include decisions where avoiding an unsupported recommendation or selecting a discriminating follow-up is better than always reporting a hit.
5. **Scientific mistakes are consequential.** Wrong units, a reversed endpoint, inappropriate pooling, invalid statistical assumptions, or ignoring context should reduce verified utility or invalidate a declared analysis.
6. **Explanatory text is insufficient.** A polished report with fabricated evidence or poor decisions must fail the applicable checks.

These gates test whether the environment rewards useful reasoning behaviour. They cannot prove that a model internally uses a particular reasoning process.

### 9.3 Avoid turning every task into a coding exercise

Provide standard parsers, data dictionaries, basic plotting/model utilities and an example lab request. Keep substantive choices unresolved: which data are comparable, which hypothesis to test, which assay is worth its cost, which candidates to prioritise, and when evidence justifies stopping.

Do not make obscure command syntax or a missing dependency the main source of difficulty. Conversely, allow reproducible code to be part of a valid solution when it is scientifically useful.

### 9.4 Reasoning-oriented task variations

Within scientifically valid families, vary:

- An apparent promising signal that disappears under the relevant control.
- A cheap assay that is correlated with the objective in one context but unreliable in another.
- Two plausible mechanisms that predict similar initial data but different permitted follow-up outcomes.
- A high-scoring candidate with insufficient evidence on a required second endpoint.
- A trial design with high apparent power caused by inflated false positives.
- A campaign where the correct decision is to stop or gather clarifying evidence.

Use declared simulators when these counterfactual conditions are not present in source measurements. Synthetic worlds should expose a clear scientific model class and realistic assumptions, while hiding the specific instance parameters.

### 9.5 Reasoning and binary acceptance

Binary rewards can still demand substantial reasoning: each predicate concerns the quality or validity of the final scientific work, and the environment makes that work depend on evidence gathered under constraints.

Do not reward the length, style or claimed sophistication of a rationale. Hypotheses and evidence summaries provide inspectable commitments; only objectively specified content checks should enter the binary verifier. Qualitative scientific review remains part of family admission and evaluation diagnostics.

Require the minimum set of commitments needed for the scientific question. For example, a model-discrimination task can use a bounded hypothesis ID plus forecasts, while a candidate-selection task may need only pre-result predictions, acquisition choices and evidence-backed recommendations.

## 10. Binary verifiers and scientific acceptance

### 10.1 Reward contract

Every scientifically scored attempt returns:

$$
R = \mathbf{1}\{\text{all required scientific and task predicates pass}\}
\quad\text{with}\quad R \in \{0,1\}.
$$

Use `/logs/verifier/reward.txt` as the sole reward file, containing the literal `0` or `1`. The current Harbor parser checks `reward.json` first if both files exist, so never write it as an additional diagnostic file. Harbor itself accepts more general numeric rewards; the compiler, verifier tests and learner bridge must enforce the binary restriction. [H07] [B01]

Put raw continuous metrics, bounds, individual predicate results, costs and failure explanations in `metrics.json` and, where useful, a CTRF report. They support scientific analysis and curriculum calibration. They are not auxiliary rewards, fractional credit or inputs to a hidden reward scalarization.

One Harbor trial contains all experiment rounds and one final binary verification. Native Harbor multi-step tasks aggregate by a configurable strategy; the default mean can create fractional rewards. Avoid that mode in v1. A later multi-step design must explicitly enforce a completed final milestone and binary final aggregation, including early termination. [H08]

### 10.2 Predicate design

Define the success condition before instance release. Each required predicate specifies input fields, scientific meaning, units, direction, tolerances, missing-data handling and implementation version.

For a confirmed enzyme-discovery task:

$$
\mathrm{pass} =
\mathrm{valid\ submission}
\land \mathrm{valid\ ledger}
\land \mathrm{within\ budget}
\land \mathrm{required\ confirmed\ hits}
\land \mathrm{sequence/diversity\ constraints}.
$$

A predictive variant may additionally require an error/ranking/calibration threshold on a fixed nonqueryable panel. Do not require all possible scientific metrics in every family: too many weakly justified gates make success brittle and obscure the task's actual scientific objective.

For compound optimisation, all declared evidence and endpoint constraints must hold for the required recommendation set. For trial design, statistical validity and required power/precision must both hold before efficiency can qualify. A supported no-go can pass only in a family with an explicit, objectively verifiable no-go rule. Writing “insufficient evidence” does not generically satisfy a task.

### 10.3 Threshold selection and difficulty

Prefer externally meaningful endpoint thresholds, target intervals or statistical bounds when the scientific context supplies them. Otherwise define a transparent benchmark criterion and calibrate it on training/development data with fair reference policies. Publish that interpretation.

Freeze thresholds and tolerances before evaluating the target policy or sealed holdout. A compiler may reject objectively infeasible instances, but must record rejection criteria and rates; do not keep changing hidden thresholds until a particular evaluation model passes.

Generate easy, standard and difficult instances through budgets, initial evidence, source groups, noise and reviewed threshold ranges. Each still produces binary reward. A valid reference should demonstrate feasibility under the task's permitted information and compute, not by reading hidden labels.

### 10.4 Trusted grading sequence

1. Obtain service-origin finalized ledger evidence through Harbor collection.
2. Verify episode/task identities, health, closure, ledger digest and any committed submission hashes.
3. Parse only the declared agent artifacts as untrusted data, enforcing schemas and size/type constraints.
4. Reconstruct claimed observations and costs from the authoritative ledger.
5. Evaluate maintained scientific predicates against trusted data and the public contract.
6. Write diagnostic records and atomically publish one binary reward.

For v1, final predictions are data and trial designs use a bounded declarative schema. If a later family accepts executable predictors, run them in a restricted inference environment with features only, then pass data-only predictions to a scorer holding labels. Resource-limit that execution, validate outputs, and prevent submitted code from creating reward files. An independent verifier container alone does not make arbitrary submitted code trustworthy. [H01] [B03]

Illustrative entry-point contract:

```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
exec python /tests/grade.py
```

In `grade.py`, explicitly handled invalid submissions return a scored failure and write `0`. A healthy passing submission writes `1`. Missing trusted data, broken service evidence and evaluator exceptions propagate without writing a reward. Do not initialize reward to zero and later overwrite it: a verifier crash would otherwise masquerade as a valid scientific failure.

The public task instructions should state the scientific work and output requirements directly. Keep details of reward plumbing in authoring/verifier documentation, following the upstream guidance on clear instructions. [B01]

### 10.5 Scientific failure versus infrastructure failure

| Outcome | Binary/scoring treatment |
| --- | --- |
| Valid experiment produces low activity or no desired effect | Valid observation; final result depends on the declared campaign objective |
| Declared supported no-go predicate passes | Valid reward `1` |
| Healthy completed investigation misses its objective | Valid reward `0` |
| Missing/malformed final submission, fabricated evidence or violated constraint | Valid reward `0` when trusted episode evidence is healthy |
| Agent exceeds its time, action or compute budget | Grade according to the declared deadline/completion rule; attributable incomplete work is `0` |
| Invalid or unsupported experiment request | Reject without revealing data; enforce a bounded request count; final task still gets binary evaluation |
| Candidate's clinical design fails a prespecified bound or does not demonstrate the required precision | Valid reward `0` under the published acceptance criterion |
| Corrupt source/cache, unavailable supported assay service, failed trusted artifact collection, verifier crash | Invalid/unscored infrastructure attempt; no fabricated reward |
| Nonbinary, nonfinite, missing or unparsable reward | Invalid result; reject from training and investigate |

Consume a reward only if Harbor's `TrialResult.reward_valid` is true and its expected scalar is exactly zero or one. Preserve structured exceptions and error policies. Reward-file/verifier failures are not automatically retried by all Harbor defaults; configure bounded infrastructure retries deliberately. Unknown custom exceptions also require explicit classification. [H09] [H13]

Proposed default: allow at most two retries for explicitly classified transient setup/transport/service failures, with fresh trial state and the same immutable scientific scenario. Quarantine deterministic source/schema/verifier defects immediately. Never retry a valid zero merely to seek a passing result.

An agent must not obtain advantageous selection by provoking an “infrastructure” label. Repeated or policy-induced faults need cause analysis and an explicit published treatment. Preserve all attempts and denominators; do not silently delete inconvenient outcomes or report the best successful retry.

### 10.6 Domain metrics remain useful

| Verifier family | Binary gates | Separate scientific diagnostics |
| --- | --- | --- |
| Measured campaign | Required acquired evidence, objective threshold, budget, feasibility/diversity | Hit yield, best/mean activity, constrained regret, cost per hit |
| Prediction | Required metric bounds, output coverage, group and leakage checks | Error/ranking metrics, Brier/log scores, calibration and group breakdowns |
| Model discrimination | Identifiable decision/model criterion or declared predictive loss bound | Confusion, parameter error where meaningful, experimental cost |
| Perturbation | Fixed context/phenotype and required prediction/selection bounds | Signature response, predictive accuracy, evidence dependence |
| Trial design | All required validity, power/precision, scenario and resource predicates | Null rejection rates, confidence bounds, power, expected/max sample size |

A utility-versus-budget curve can be diagnostic. Define a fixed-budget integral of supported utility, update only after a complete batch is released, and extend the final supported utility to the same budget horizon if the agent stops early. Never let arbitrary result-row order create fictitious earlier discoveries.

Forecasts for agent-selected experiments are useful records, but easy-to-predict acquisitions can inflate those scores. Use a fixed nonqueryable audit panel for a required predictive gate. Report raw proper scores and baselines rather than treating a transformed number as intrinsically meaningful.

### 10.7 Clinical statistical acceptance

Start with a bounded two-arm continuous/binary-endpoint design schema, then add reviewed group-sequential designs. Use analytical calculations or enumeration when applicable. A pinned reference library such as rpact supports relevant fixed, sequential and adaptive methods; adaptations based on interim effects require appropriate error-preserving procedures. [D17]

A family defines population, endpoint, estimand, null/alternative scenarios, permitted analysis/adaptation rules, sample-size ceiling and required operating characteristics. The verifier checks all of them. Always rejecting cannot pass a false-positive bound; never rejecting cannot pass a power requirement.

For simulation, specify aims, data-generating mechanisms, estimands, methods and performance measures, following the ADEMP framework. Monte Carlo uncertainty is part of the acceptance rule. For `M` independent binary outcomes:

$$
\operatorname{MCSE}(\hat p)\approx\sqrt{\hat p(1-\hat p)/M}.
$$

At `p = 0.025` and `M = 10,000` this is about `0.00156`. A rejection-rate estimate near a threshold is not exact evidence of compliance. [D18]

Prespecify a fixed simulation count or a valid sequential procedure, one-sided bounds, numerical tolerances and any adjustment needed for joint claims over scenarios. A typical rule requires the null-rate upper bound to be below `alpha + delta` and the power lower bound above the required target. The tolerance `delta` must be declared and justified, rather than introduced after observing results.

At the promised final computational budget, a healthy evaluation whose bounds do not establish the required condition yields `0`. A broken evaluator or missing promised computation is infrastructure failure. This distinction prevents borderline scientific uncertainty from becoming a free unscored attempt.

Repeatedly inspecting ordinary confidence intervals and extending only borderline simulations can invalidate coverage. Use fixed counts, sequentially valid bounds or a prespecified error-spending rule. A repeatable seed does not remove Monte Carlo error. Passing a finite scenario suite establishes the defined benchmark predicate; it does not certify all nuisance-parameter values or real-world clinical adequacy.

### 10.8 Verification of the verifier

Each family needs reviewed known-good solutions, no-op runs, scientifically wrong submissions, and adversarial artifacts. Check sign/units errors, endpoint omission, censoring misuse, invalid adaptation, confounded pooling, duplicate evidence, forged ledgers and attempts to write local reward files.

Require equivalent legitimate implementations to receive equivalent decisions within declared tolerances. Test boundary cases and nonfinite/missing values. A verifier change creates a new family/verifier version and requires re-admission of affected instances.

## 11. Worked task-family specifications

The following are implementation-ready family outlines. Numeric pool sizes, budgets and thresholds remain proposals until validated against a pinned source. Every instance resolves them explicitly and emits a standard Harbor leaf.

### 11.1 Enzyme activity campaign

**Scientific question:** Which allowed variants should be measured next to obtain three supported activity hits under a fixed assay and budget?

**Data:** A reviewed IRED or other eligible enzyme campaign. FLIP2 Amylase may be used if the benchmark exposure policy permits; reserve its entire AMY_BACSU campaign when the overlapping Terminal-Bench-Science task is an independent evaluation target. Preserve the source's activity definition; do not relabel stain-removal activity or a generic score as `kcat`. [D01] [B04]

**Public inputs:** Candidate sequences, assay/condition description, 24–40 initial observations where supported, optional cached sequence representations, a public hit threshold, sequence/diversity constraints and a fixed query budget.

**Interaction:** For a 24-credit instance, allow six rounds of up to four unit-cost assays. Each request commits predictions before results. The agent fits or revises a small CPU model and chooses exploration or exploitation.

**Outputs:** Three distinct recommendations, evidence IDs, concise limitations and reproducible analysis. A separately declared predictive variant also supplies predictions for an unqueryable panel.

**Reward `1` iff:** The required number of recommendations has eligible acquired evidence above the public threshold, all constraints hold, and the service ledger confirms valid budget/round use. The initial evidence must not trivially satisfy the entire task. Otherwise `0`.

**Scaling axes:** Independent campaigns, admissible sequence groups, initial evidence subsets, pool construction, budget, mutation/diversity constraints and reviewed threshold bands. A source with one assay condition cannot support arbitrary condition optimisation.

**Admission evidence:** Fair reference passes; random and frozen-ranking baselines provide difficulty calibration; adaptive references improve with feedback across the admitted suite. Negative cases include hidden-label headers, fictitious repeated measurements and unsupported conditions.

### 11.2 Protein stability or property targeting

**Scientific question:** Which allowed variants meet a specified property goal while respecting sequence constraints?

**Data:** Reviewed FLIP2 Hydro stability or Rhomax spectral measurements, with selected ProteinGym assays as later extensions. Keep their measured endpoints and directions separate. [D01] [D02] [D03]

**Public inputs and actions:** Protein background, candidate variants, initial evidence, cached representations and a measurement catalogue. Choose batches to reduce uncertainty about stability or a target property interval.

**Reward `1` iff:** The specified number of distinct supported candidates meets the assay-specific threshold or target interval and all distance/diversity/evidence requirements. A held-out prediction gate appears only in a declared predictive variant.

**Scaling axes:** Protein backgrounds, supported mutation-distance regimes, target intervals, initial evidence and acquisition budget. Cross-background transfer requires held-out backgrounds, not just reshuffled variants.

**Scientific reasoning:** A target-interval task makes unconditional maximization incorrect. Background dependence and conflicting feasibility constraints require comparing evidence and uncertainty.

**Novel design extension:** New sequences require a separately identified surrogate or prospective track. A predicted structure/stability score is not measured function.

### 11.3 Compound assay allocation and optimisation

**Scientific question:** Which compound–assay measurements best resolve a constrained candidate-selection decision?

**Data:** A pinned Biogen ADME pack with source-specific transforms and missingness; matched ChEMBL/BindingDB series can add potency/selectivity families after review. [D05] [D06] [D08]

**Public inputs:** Standardized structures, assay availability, initial measurements, endpoint desirability/constraints, diversity rules and action costs. Cost units are simulated resource weights unless actual laboratory costs are supplied.

**Interaction:** Choose between measuring another compound and acquiring a decisive endpoint that exists in the source but has not yet been revealed to the agent. Update CPU models and uncertainty as permitted data arrive.

**Reward `1` iff:** The required recommendation set has all mandated measured endpoints, satisfies each constraint and any fixed utility floor, and respects budget/diversity rules. A positive-selection instance must have a feasible supported solution. A no-go variant must define a verifiable no-go rule separately.

**Scaling axes:** Independent matched series, scaffold/context groups, eligible endpoint subsets, missingness patterns already present in the source, cost schedules and evidence budgets. Do not manufacture missing measurements.

**Scientific reasoning:** The limiting endpoint should influence acquisition. A single-score greedy ranking is a useful baseline to beat, not presumed inadequate by definition.

**Negative cases:** Favorable imputation of missing assays, maximizing every raw endpoint, stereoisomer conflation, treating censoring as equality, unsupported selectivity and claims of clinical safety from ADME surrogates.

### 11.4 Evidence-guided target investigation

**Scientific question:** Which permitted perturbations distinguish hypotheses about a specified cellular phenotype?

**Data:** Frozen Open Targets evidence for context plus independently partitioned Replogle Perturb-seq outcomes; an alternative controlled family uses a reviewed causal simulator. Remove contextual evidence derived from the held-out outcome source and downstream aggregates. [D10] [D12] [D13]

**Public inputs:** Candidate genes/perturbations, one explicit cellular context, evidence records, controls, a fixed signature/phenotype definition and a budget.

**Interaction:** Commit predicted responses, choose interventions, inspect measured expression summaries and revise the next choices. Keep evidence IDs and the context of every observation.

**Reward `1` iff:** The required context-specific selection or prediction criterion is met with valid evidence and controls. In a simulator, an identifiable hypothesis/decision can be the target. In measured replay, agreement with the specified phenotype does not establish disease mechanism or therapeutic benefit.

**Scaling axes:** Independent studies/contexts, eligible perturbation groups, phenotype definitions approved before partitioning, evidence subsets and budgets. Split related cells/replicates by perturbation/study as appropriate.

**Negative cases:** Ranking only an evidence aggregate that already encodes the answer; mixing cell contexts; splitting cells from one experiment across evaluation partitions; presenting a signature change as clinical efficacy.

### 11.5 Clinical trial design and stress testing

**Scientific question:** Which permitted design meets stated operating-characteristic and resource constraints under a declared scenario envelope?

**Data:** Dated registry context plus an independently specified statistical simulator. Registry records provide context, not hidden patient outcomes. No patient-level clinical data are required for v1. [D14] [D15]

**Public inputs:** Endpoint/estimand, comparison, planning effect range, nuisance scenarios, allowed design/analysis menu, false-positive and power/precision requirements, sample-size ceiling and a budget of development evaluations.

**Interaction:** Submit a candidate design to the lab service's simulation endpoint, use development results to identify weak assumptions and revise the design, then commit a final declarative analysis specification. Final verification uses independent streams and held-out parameter combinations.

**Reward `1` iff:** Every prespecified validity, power/precision and sample-size/efficiency criterion passes under the declared statistical rule. An unsupported or statistically invalid design receives `0`. A no-go is acceptable only in an explicit design-infeasibility variant with an objective verifier.

**Scaling axes:** Reviewed endpoint models, design menus, effect/nuisance regimes, dropout/recruitment assumptions, budgets and sample ceilings. New seeds alone test repeatability; new parameter/mechanism regimes test stronger generalization.

**Scientific reasoning:** Increasing sample size cannot repair an invalid analysis rule. Stress feedback must expose meaningful assumptions or trade-offs within the permitted computational budget.

**Negative cases:** Reporting power alone, post-hoc endpoint selection, repeated unadjusted testing, ignored dropout and treating aggregate registry results as individual participant data.

## 12. Family compiler and task admission

### 12.1 Compilation stages

| Stage | Output | Required check |
| --- | --- | --- |
| Source registration | Frozen dataset and provenance manifest | Rights, identities, context, quality and independent-origin grouping |
| Family validation | Reviewed scientific contract | Supported actions, parameter dependencies, verifier and fair reference |
| Split assignment | Immutable group partitions and exposure map | No prohibited descendants cross train/development/evaluation |
| Instance sampling | Resolved source slice and parameters | Coverage, nontriviality, feasibility and bounded runtime |
| Asset construction | Public inputs, service data and verifier data | No forbidden labels/metadata in public views or image layers |
| Verifier/reference instantiation | Versioned acceptance code and solution | Scientific predicates agree with instructions and source semantics |
| Narrative rendering | Concrete `instruction.md` and task card | Uses only approved public facts; no new assumptions or outputs |
| Native Harbor packaging | Complete immutable task directory | Recognized configuration fields, no artifact collisions, pinned builds |
| Harbor admission jobs | Oracle/no-op/negative/baseline results | Binary outputs, isolation, repeatability, resource and reasoning checks |
| Catalog publication | Accepted task plus hashes and admission report | Family/split lineage preserved; correct publication policy |

The task writer may use an LLM to improve clarity or propose bounded variants. Its inputs are the public objective, context, tools and constraints. Hidden outcomes are not required for prose generation. Generated text must not change the compiled scientific contract.

### 12.2 Pseudocode

```python
def compile_family_instances(family, dataset_pack, split_registry, seeds):
    validate_reviewed_family(family, dataset_pack)
    for seed in seeds:
        params = sample_valid_parameters(family, dataset_pack, seed)
        plan = resolve_scientific_instance(
            family, dataset_pack, params, split_registry
        )
        if not scientific_eligibility(plan):
            record_rejection(plan, reason="eligibility")
            continue
        task = emit_native_harbor_task(plan)
        validate_package_and_visibility(task)
        report = run_harbor_admission_jobs(task, family.admission_profile)
        if report.accepted:
            freeze_and_register(task, report)
        else:
            record_rejection(plan, reason=report.failure_reason)
```

This is proposed orchestration code. `run_harbor_admission_jobs` creates Harbor Jobs/Trials; it does not execute a custom sandbox loop.

### 12.3 Reference solutions and feasibility

The reference `solution/solve.sh` must solve the task through the same public evidence, APIs and budgets. It may implement a competent scientific baseline or a well-designed analysis; it must not contain an instance-specific hidden answer table.

Separate a privileged feasibility witness from the fair reference. A builder can inspect all labels to prove that the stated objective is possible, but such a witness does not prove that an agent can reach it with the allowed information. Record both kinds of evidence when used.

Every released deterministic instance should pass its oracle check and fail a no-op check. As a proposed first-release robustness gate, run the fair oracle five times on fresh trials and require five passes; run no-op five times and require five failures. These are proposed corpus gates informed by the upstream repeated-oracle recommendation, not results already obtained. [B05]

Run broader scientific negative and adversarial suites for every family version and affected variation class. For stochastic tasks, pin scenario streams or define a statistically justified reliability criterion rather than assuming five repetitions prove universal reliability.

### 12.4 Scale without weakening review

Review the family once, review representative boundary instances, and automatically validate every compiled instance. Re-review when a new assay semantic, source type, parameter regime, mechanism or verifier changes the scientific problem.

Expensive reference analysis may reuse immutable cached features, but not previous trial observations or mutable ledgers. Reuse build layers/images by content hash while preserving full task self-containment and reproducibility. Track compilation throughput, rejection causes and cost before increasing requested instance counts.

A changed verifier invalidates affected admission reports. A changed public task, dataset snapshot or partition creates a new instance/version. Do not mutate a task under a name used in training and evaluation records.

### 12.5 Commands

The compiler commands below are **proposed new fork commands**:

```bash
python -m rl_data.science.datasets.ingest --manifest packs/ired.yaml
python -m rl_data.science.compiler --family families/enzyme_activity.yaml --count 50 --split train
python -m rl_data.science.admission --catalog catalogs/enzyme_pilot.json
```

The count is a requested number of admitted instances, not a promise of data coverage. Return an explicit shortfall/rejection report rather than weakening constraints to reach it.

Actual Harbor execution patterns at the inspected revision:

```bash
harbor run -p tasks/life-sciences/biology/enzyme-activity-f001-a73c -a oracle -e docker -k 5
harbor run -p tasks/life-sciences/biology/enzyme-activity-f001-a73c -a nop -e docker -k 5
harbor run -p tasks/life-sciences/biology -a terminus-2 -m '<provider/model>' -e docker -n 8 -k 4
```

Here `-n` controls concurrent trials and `-k` repeats attempts on each task. It does **not** generate new scientific instances. New instances come from the family compiler. Validate command options against the pinned CLI when implementation begins. [H10]

Local dataset discovery checks immediate child task directories rather than recursively traversing the domain/field hierarchy. The example above runs the biology subset. For a mixed-domain catalog, the compiler emits an explicit Harbor `JobConfig.tasks` list and the launcher uses `harbor run -c catalogs/science_pilot.yaml`. Do not pass the entire nested `tasks/` root and assume all descendants are discovered. [H15]

Illustrative native job manifest; run from the repository root, or have the compiler resolve task paths explicitly for the execution host:

```yaml
schema_version: 1
job_name: science-pilot
jobs_dir: jobs
n_concurrent_trials: 8
n_attempts: 4
environment:
  type: docker
agents:
  - name: terminus-2
    model_name: "<provider/model>"
    kwargs:
      collect_rollout_details: true
      enable_summarize: false
tasks:
  - path: tasks/life-sciences/biology/enzyme-activity-f001-a73c
  - path: tasks/physical-sciences/chemistry/compound-allocation-f001-b82d
```

The two leaf names and model identifier are examples to resolve after compilation. Job schema `1` is an integer and differs from the task TOML schema string `"1.4"`. Relative task paths are resolved from the launch working directory, not automatically from the job-manifest directory. [H15]

## 13. Harbor execution and compute

### 13.1 Canonical task configuration

This illustrative configuration uses the inspected Harbor schema. The lab command and scientific package are proposed fork components. The corresponding field types and collection pattern were checked against the pinned `TaskConfig` model; no container run is implied. [H02]

```toml
schema_version = "1.4"
artifacts = [
  { source = "/app/output/submission.json" },
  { source = "/app/output/analysis.py" },
  { source = "/app/output/report.md" },
  { source = "/state/ledger.json", service = "lab" },
  { source = "/state/finalized.json", service = "lab" },
]

[task]
name = "scitmax/enzyme-activity-f001-a73c"
description = "Choose assay batches and identify supported activity hits within a fixed experimental budget."
keywords = ["enzyme-design", "experimental-design", "active-learning"]

[metadata]
domain = "life-sciences"
field = "biology"
subfield = "enzyme-engineering"
tags = ["measured-replay", "binary-reward"]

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
command = "python -m scitmax_lab.admin freeze --state-dir /state"
timeout_sec = 15.0

[verifier.environment]
network_mode = "no-network"
build_timeout_sec = 600.0
cpus = 2
memory_mb = 4096
storage_mb = 10240
gpus = 0
workdir = "/app"
```

Explicitly set verifier resources: defining `[verifier.environment]` does not mean unspecified resource fields inherit the agent values. Include required analysis/report artifacts only for families that actually verify or audit them; requiring a file does not imply grading prose quality. In this example, `analysis.py` is an audit artifact and is not executed in the trusted label-bearing verifier. A predictive variant adds its prediction data artifact.

Keep `schema_version` a string. `artifacts` is top-level. Add real author information during implementation; do not publish placeholder identities.

### 13.2 Multi-container network profile

Illustrative `environment/docker-compose.yaml`:

```yaml
services:
  main:
    build:
      context: .
      dockerfile: Dockerfile
    working_dir: /app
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
      test:
        - CMD
        - python
        - -c
        - "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read()"
      interval: 2s
      timeout: 3s
      retries: 20
networks:
  task:
    internal: true
```

The agent reaches `http://lab:8000`. The Compose package must provide the image entry points and pinned dependencies. Use explicit allowlisted `COPY` instructions; `COPY . /app` could accidentally include the lab's private build context. Do not share lab state, host sockets, administrative credentials or writable oracle volumes with `main`.

This offline topology assumes the LLM client/Harbor agent harness runs outside the agent container and issues terminal operations through Harbor. An installed agent that contacts its model provider from inside `main` needs a separately reviewed provider-access profile. The internal network alone will not permit those requests.

The sidecar resources are additional to the agent resources. Final verification follows teardown of the agent environment in this profile. Profile aggregate CPU/memory and verify actual limits/network behavior before claiming backend equivalence. [H03] [H04]

### 13.3 Compute envelope

| Component | Proposed first-release target |
| --- | --- |
| Agent scientific workspace | 2 vCPU, 4 GiB memory, no GPU |
| Replay sidecar | Up to 0.5 vCPU and 512 MiB; mostly lookup and bookkeeping |
| Typical scientific compute | Target p95 at or below 300 aggregate CPU-seconds, excluding LLM inference and one-time image builds |
| Agent wall timeout | 600 seconds including the interaction loop |
| Final verifier | 2 vCPU, 4 GiB, at most 120 wall seconds |
| Collection hook | 15 seconds for replay freeze/export |
| Experimental budget | Family-specific action credits, rounds and batches; unrelated to cache speed |

These are profiling targets and configuration limits, not measured performance. Harbor's CPU quota and wall timeout are not a 300 cumulative CPU-second meter. If a strict cumulative CPU budget is needed, implement and test host-side accounting through the Harbor integration, or choose quota/time limits whose worst-case product satisfies it. Do not invent a `scientific_cpu_seconds` Harbor configuration field.

Small replay lookups, regularized regressions, lightweight tree models, cached sequence/chemical representations and vectorized simulations are suitable starting workloads. Whole-proteome inference, large structure prediction, molecular dynamics and online docking campaigns are offline preparation or separately budgeted tracks.

### 13.4 Caching and versions

Cache immutable features, approved predictor outputs and static source transformations. Cache keys include canonical entity, assay/context, source release, model weights/version, feature code, fit partition and numerical settings.

Never share acquired labels, mutable budgets, episode state or agent-produced files between trials. Warm caches must not change experimental action cost. A missing supported cache entry is a build/admission defect or infrastructure error, not a negative biological outcome.

Pin container base images and dependencies, source checksums, compiler version, verifier version, simulator version and random streams. Build-time downloads must verify content identities; trial-time package installation is outside the offline profile.

### 13.5 Programmatic execution

At the inspected revision, the factories are `await Trial.create(config)` and `await Job.create(config)`, followed by `await trial.run()` or `await job.run()`. A custom policy harness implements Harbor's `BaseAgent` interface and receives the managed environment. [H03] [H05] [H10]

Expose only main-container terminal execution and the scientific CLI to the policy. Host-side service execution, artifact routing and administrative freeze are orchestration capabilities, not model tools.

Keep backend-specific behavior in Harbor configuration/integration. Any new backend must pass service isolation, artifact provenance, no-network, cleanup, error-classification and binary-output checks before joining the supported matrix.

## 14. Training and curriculum

### 14.1 Training boundary

Use Harbor trials for all rollouts. Keep an existing optimiser such as TMax's DPPO initially if it fits the desired model stack; adapt its rollout ingestion rather than its scientific environment implementation.

The learner bridge selects immutable task IDs, starts Harbor trials with a fixed policy version, ingests results and constructs training batches. It must not rerun a second grader or substitute a score calculated from local metrics.

### 14.2 Agent and token interface

First assess the built-in `terminus-2` agent with `collect_rollout_details=true` and summarization disabled for the pilot. Reuse or adapt TMax's Harbor agent only where needed. A custom import uses `-a package.module:Class` at the inspected revision. [H06] [H10] [R24]

Harbor's rollout-detail schema contains optional per-turn full prompt token IDs, completion token IDs, log probabilities and an `extra` field. Availability depends on the model backend. It has no dedicated loss-mask field, so the bridge must explicitly construct/persist completion masks and any required segment metadata. ATIF/trajectory text alone is insufficient for a loss requiring exact policy log probabilities. [H11]

Verify tokenizer/chat-template identity, model/policy version, token/log-probability alignment, tool-result masking and terminal reward association. Full prompts recur across turns; do not count them repeatedly as newly generated training tokens. Disable unsupported summarization/subagent trajectories until segment-aware ingestion is implemented.

### 14.3 Rollout record

| Group | Required fields |
| --- | --- |
| Task lineage | Harbor task reference/hash, family/version, instance ID, dataset snapshot, outer split, difficulty band |
| Attempt lineage | Harbor trial ID, lab episode nonce, sibling group, retry lineage and frozen scenario |
| Policy lineage | Checkpoint/version, tokenizer/template, inference configuration and collection policy |
| Learning data | Exact token arrays/log probabilities where required, completion masks and sequence boundaries |
| Reward | Expected scalar value in `{0,1}` only when Harbor `reward_valid` is true |
| Diagnostics | Predicate outcomes, scientific metrics, infrastructure status, cost and artifact references |

Reject malformed, nonbinary or invalid results before advantage computation. A legitimate zero remains a learning example. Infrastructure failures are reported and handled by explicit policy; they are not silently converted to zero or one.

### 14.4 SFT and sparse-reward curriculum

Generate initial demonstrations from competent references/teachers run through the same Harbor tasks and lab API. Demonstrations must not contain privileged labels unavailable at the corresponding time. A builder's omniscient witness is unsuitable as a normal agent trajectory.

Binary rewards can be sparse. All-zero or all-one sibling groups provide no outcome contrast for group-relative updates. Address this through reviewed difficulty tiers, sufficient initial demonstrations, balanced task selection and informative sibling groups—not fractional reward shaping.

| Stage | Scientific demand | Instance design |
| --- | --- | --- |
| A | Interpret evidence and obey constraints | Small pools, clear endpoint semantics, ample evidence |
| B | Make one consequential acquisition | Limited initial information and one useful assay batch |
| C | Adapt across rounds | Feedback changes plausible rankings or hypotheses |
| D | Resolve trade-offs and transfer | Multiple endpoints, costs, contexts or mutation regimes |
| E | Robust experimental/trial design | Competing mechanisms, misspecification and valid stop/go rules |

Track training/development pass-rate distributions by family and difficulty. Adjust sampling with those data while keeping final evaluation sealed. Preserve domain coverage floors; do not drop hard or sparse domains until only easy scientific bookkeeping remains.

At least 80% of a main experimental-design curriculum can be targeted at multiple consequential decisions with feedback; treat this as a proposed composition goal, not a measured property. Keep supporting analysis/audit tasks explicitly labeled.

### 14.5 Same-family generalization

Two distinct evaluation questions matter:

1. **New instances of known families:** the scientific workflow/verifier template is familiar, but held-out source groups, candidate sets, contexts or parameter regimes require new decisions.
2. **New scientific families:** both the workflow and its scientific contract are held out.

Support the first as the immediate scaling objective and preserve a smaller held-out-family track as a stronger transfer test. Separate these from weaker within-campaign interpolation. Shared family templates are intentional; shared hidden outcomes across independent train/test claims are not.

### 14.6 Live experiments and learning

Fast replay/simulation versions are the default for synchronous RL. Physical experiments may complete under a later policy version and must not silently become fresh on-policy rollouts.

Use the lab adapter to collect prospective results with policy/protocol/sample lineage, then review and publish new immutable data versions for later training. Live trajectories can support SFT or a separately justified offline-learning setup. Unchosen actions have no observed counterfactual outcomes.

## 15. Evaluation and release gates

### 15.1 Evaluation matrix

Report results by evidence mode, scientific family and generalization level:

| Axis | Required distinctions |
| --- | --- |
| Evidence | Historical replay, simulation, surrogate and prospective measurement |
| Generalization | Within-campaign interpolation, new source groups in known families, new families |
| Scientific objective | Confirmed discovery, held-out prediction, mechanism discrimination, design validity |
| Exposure | Unexposed according to the declared audit, source-overlapping, or known benchmark-exposed |
| Difficulty | Declared evidence/budget/constraint tier |

“Unexposed” is relative to known training and data construction, not proof about every pretrained model's history. Public-source memorization remains a limitation.

The primary metric is binary pass rate, accompanied by valid/invalid counts and uncertainty. Report family-macro averages and instance-weighted averages separately so large families cannot silently dominate. Cluster uncertainty by the independent campaign/study unit when that is the intended claim.

### 15.2 Baselines and ablations

Compare matched-budget random acquisition, frozen initial-data ranking, greedy exploitation, a suitable uncertainty-aware acquisition method, analytical/reference designs, and the starting terminal-agent checkpoint.

Run no-feedback, no-context and no-uncertainty ablations where interpretable. Admission to an `adaptive_reasoning` track requires evidence that feedback and relevant scientific information improve decisions over a suite; a persuasive report is not such evidence.

An effective generic optimizer is a valid baseline. If it solves a family without scientific distinctions, either strengthen the task scientifically or describe it as optimization skill rather than claiming deep scientific reasoning.

### 15.3 Metrics

| Metric class | Examples |
| --- | --- |
| Primary | Binary pass rate, family-macro success and valid attempt denominator |
| Scientific diagnostics | Hit yield, constrained utility/regret, prediction/calibration metrics, operating-characteristic bounds |
| Experimental behavior | Valid rounds, informative controls, cost per result, repeated or unsupported actions |
| Reliability | Invalid infrastructure fraction, collection failures, deterministic replay and verifier reproducibility |
| Efficiency | Aggregate CPU, wall time, tokens, build/cache cost and experimental credits |
| Scale/diversity | Family, independent campaign, distinct instance, prompt variant and trial counts |
| Exposure | Exact-source/campaign overlap and excluded benchmark tasks |

Do not feed these diagnostic quantities back as undeclared auxiliary rewards. A future change to reward semantics would require a new explicit design decision and version.

### 15.4 Admission and release gates

| Gate | Required evidence |
| --- | --- |
| Source integrity | Pinned source bytes, terms, transformations and campaign identities |
| Scientific validity | Reviewed endpoint/context, action eligibility, predicate meaning and reference reasoning |
| Family validity | Parameter dependencies and boundary cases checked; unsupported combinations rejected |
| Split integrity | Descendants follow source groups; no prohibited overlaps; benchmark exposure recorded |
| Native packaging | Standard Harbor leaf, valid task schema, namespace and exact required assets |
| Public/private separation | No hidden labels in agent files, image layers, metadata, features or narrative |
| Service correctness | Atomic batches/budgets, idempotency, fresh trial state and sealed final evidence |
| Artifact integrity | Service-origin receipts; no overlapping export/restore paths or agent shadowing of trusted state |
| Binary scoring | Exactly one reward file, values only `0` or `1`; diagnostics cannot override it |
| Verifier validity | Fair oracle passes; no-op and meaningful scientific/adversarial negatives fail |
| Reasoning value | Feedback/context ablations support the claimed track |
| Resource fit | Measured attempt and verifier costs satisfy the declared profile |
| Learner integration | Exact trajectory association, masks and binary/invalid handling verified |
| Reproducibility | Pinned inputs/images/versions reproduce decisions within defined tolerances |

The representative backend integration suite must exercise concurrent requests, changed payloads under the same idempotency key, round exhaustion, stale/cross-trial references, mutated clients, forged files, background processes, collection failure, path collisions and no-network enforcement.

As a proposed pilot reliability target, keep unscored infrastructure attempts below 1%, reporting sample size and uncertainty. This is a target, not a measured guarantee.

### 15.5 Training release and evaluation release

For a reproducible training release, distribute oracle/verifier assets only when source rights permit, while keeping them inaccessible to the policy during trials. Clearly mark these tasks as training-eligible.

For sealed evaluation, keep appropriate hidden assets on restricted infrastructure and apply evaluation canaries where useful. Preserve the original Terminal-Bench-Science canary and exclusion intent for its benchmark content; do not copy it indiscriminately into newly authored training tasks and then train on those files. [B05]

If training uses the AMY_BACSU source campaign, report the overlapping `protein-active-learning` task as exposed and omit it from an independent benchmark aggregate. The same registry must extend to other shared source datasets, not stop at the one overlap already found. [B04]

A task's remote publication, dataset registration or Harbor Hub upload is an implementation/release action outside this design-document deliverable. Local compilation and validation come first.

## 16. Private data and real laboratories

### 16.1 Private-data adapters

The same dataset adapter interface should accept a private snapshot without changing task-family code or the Harbor task format. Add storage/access routing, audit logs and export policy at the manifest/service layer.

Required capabilities include:

- Access-controlled raw data and separate derived public-to-agent views.
- Redaction of unrelated identifiers, free text and sensitive metadata.
- Pinned provenance and permitted-use records.
- Restricted storage and model/provider routing when organisational policy requires it.
- Explicit publication allowlists; no automatic inclusion of private oracle assets in task repositories, registries, Harbor Hub or optional catalog exports.
- Retention/deletion rules for source data, artefacts, predictions, experiment histories and model-training eligibility.

The first public-data implementation should exercise these boundaries even if both stores are locally managed. Otherwise private support becomes a redesign rather than an adapter.

### 16.2 Physical-lab adapter

The scientific agent proposes a typed experiment within a bounded capability catalogue. A laboratory adapter translates an accepted request into the laboratory's own workflow.

The live backend needs:

| Concern | Contract |
| --- | --- |
| Experiment definition | Candidate/sample identity, assay/protocol version, context, requested measurements and cost estimate |
| Authorisation | Separate validation of scientific scope, materials, spending and execution permission before dispatch |
| Scheduling | Queued/running/completed/cancelled states, expected latency and resource reservations |
| Sample provenance | Stable sample IDs and links between requested, prepared and measured material |
| Result ingestion | Instrument/source files, units, quality flags, replicate/batch identity and immutable raw-data references |
| Review | Clear distinction between failed assay, unexpected biological result and infrastructure failure |
| Cancellation | Defined cutoffs, incurred costs and prevention of duplicate physical execution |
| Policy lineage | Policy/checkpoint, task version, original request, committed predictions and human amendments |

A credential used for replay must not automatically grant physical-experiment permissions. Switching to a live backend is a separately configured deployment change with its own authorised capability catalogue.

### 16.3 Real-lab learning cycle

Use the same conceptual sequence as replay:

1. Agent proposes a batch and records predictions.
2. The lab system validates and, where required, approves the concrete work order.
3. The lab executes and returns quality-controlled observations.
4. The agent updates its scientific decision.
5. Reviewed results become part of a new immutable dataset release.

For early deployment, use shadow mode: the agent proposes experiments for scientists to review while execution remains within the existing laboratory workflow. Evaluate disagreement, predicted outcomes and experimental utility before expanding autonomy.

Clinical trial tasks remain computational design tasks. A physical-lab backend does not authorise clinical intervention or participant recruitment.

### 16.4 Harbor remains the decision runtime

The physical laboratory's scheduling/instrument system is an external scientific backend. A Harbor task's lab adapter submits authorized typed work orders and consumes observations; it does not replace the laboratory's operational controls.

For long-latency work, run bounded Harbor decision episodes: propose/commit a batch, persist its campaign and policy lineage, then create the next decision episode from the reviewed returned observations. Do not keep an ordinary synchronous RL job blocked for days or issue an immediate “experimental success” reward before results exist.

Prospective outcomes can later support a completed-campaign evaluation or a new frozen replay release. Preserve the distinction between a binary planning-task check and a binary scientific-outcome check. A valid plan is not evidence that the proposed experiment worked.

## 17. Implementation roadmap

### 17.1 Work packages

| Phase | Deliverables | Exit criterion |
| --- | --- | --- |
| P0: Pin and contract | Harbor/TMax revisions, family/instance schemas, CPU/binary profile, source/exposure registry | Schema-valid native task skeleton and agreed scientific acceptance contract |
| P1: Complete vertical slice | One source adapter, family compiler, lab sidecar/CLI, separate verifier and fair reference | One multi-round instance passes oracle, fails no-op, returns binary reward and survives isolation/failure checks |
| P2: Scale one family | Parameter validator, deterministic IDs, catalog, admission jobs and cost profiling | Tens of valid instances with distinct scientific inputs; lineage and rejection reports complete |
| P3: Scientific coverage | Protein, compound, target and trial families using the same task structure | At least one reviewed operational family in each reported domain |
| P4: Learning pilot | Harbor agent/rollout capture, SFT, learner bridge and family-aware curriculum | Small training run consumes exact binary rewards and masks; invalid trials and sibling state remain separate |
| P5: Evaluation and release | Independent holdouts, source-exposure audit, baselines, ablations and reproducible builds | Declared validity, reasoning, resource and reliability gates pass |
| P6: Private/live pilot | Private snapshot routing and asynchronous lab adapter with shadow review | Complete lineage, no duplicate jobs, explicit authorization and reproducible ingestion of new outcomes |

Scaling a single validated family is an explicit early milestone. It exercises the user's central requirement before multiplying domains and infrastructure.

### 17.2 First implementation backlog

1. Pin Harbor and update incompatible TMax dependencies; retain a reproducible environment lock.
2. Define the reviewed enzyme family and source-level benchmark exclusions.
3. Build an original-source adapter and typed public/lab/verifier views.
4. Compile one standard Harbor task with dedicated agent/lab/verifier builds.
5. Implement atomic request/commit/result/finish operations and trusted freeze/export.
6. Implement binary predicates, diagnostics and explicit invalid-infrastructure handling.
7. Add fair reference, no-op, scientific negatives and artifact/network checks.
8. Generate a small family catalog and run repeated Harbor admission jobs.
9. Profile scientific compute and simplify workloads until the CPU-minute target is credible.
10. Integrate exact Harbor rollout records with the learner, then expand source/domain coverage.

### 17.3 Minimal credible pilot

The pilot should demonstrate multiple concrete instances of one family; one complete replay investigation; one controlled simulation family; a measurable benefit from feedback; correct 0/1 outcomes; clean separation of scientific failure and infrastructure failure; fresh state for every trial; and an actual learner smoke run through Harbor.

Do not describe the system as covering all five domains until their end-to-end family checks exist. Do not target thousands of instances until source diversity, family semantics and automated admission work.

### 17.4 Ownership

Assign an engineering owner for the compiler/Harbor integration, a scientific owner for each family, a data owner for source lineage/splits, and an ML owner for training/evaluation. Trial families require relevant statistical-design review.

Approve family contracts and substantive revisions through domain and technical review. Generated instance counts can scale much faster than human reviews only after these contracts and automated checks are trustworthy.

## 18. Risks, decisions and definition of done

### 18.1 Main risks

| Risk | Consequence | Required response |
| --- | --- | --- |
| Blind task multiplication | Large corpus contains little independent scientific variation | Family eligibility, semantic deduplication and separate campaign/instance counts |
| Dataset/benchmark overlap | Evaluation rewards memorized outcomes | Campaign-level exposure registry and independent aggregate exclusions |
| Binary rewards are too sparse | Weak learning signal | Demonstrations, development-calibrated difficulty, useful sibling groups and coverage floors |
| Fragile thresholds | Numerical noise determines completion | Scientific margins, fixed precision rules and boundary/reference checks |
| Generated answer keys | Incorrect science becomes supervision | Maintained predicates, original evidence and domain review |
| Surrogate exploitation | Predicted quality fails experimentally | Separate evidence track, applicability limits and later prospective validation |
| Hidden labels leak | Agent bypasses experiments | Public-image allowlists, private sidecars, separate verification and source-overlap reporting |
| Artifact collision or incomplete freeze | Agent state is mistaken for trusted evidence | Disjoint paths, service provenance, finalized receipts and invalid-result handling |
| Compose/network mismatch | Public access or cross-trial access remains possible | Audit effective networks and validate actual backend connectivity |
| Wrong failure attribution | Broken infrastructure becomes a negative label, or scientific failure disappears | Explicit status policies, complete denominators and bounded retries |
| CPU cost grows with task scale | Rollout throughput collapses | Cached features, small supported workloads and measured aggregate resource budgets |
| Live result latency | Stale policies and duplicate execution | Asynchronous work orders, idempotency and frozen subsequent training releases |

### 18.2 Decisions already made

The design does not require another scoping round. Harbor is the execution framework; tasks follow the Terminal-Bench-Science structure; all valid task rewards are binary; task-family generation is the scaling mechanism; public sources and CPU-minute attempts are first; private/live support follows through the same scientific contracts.

Remaining implementation choices are the exact eligible source releases, first learner/checkpoint, validated CPU workload sizes, development-calibrated thresholds and later laboratory/storage adapters. Record these in versioned configuration and review evidence.

### 18.3 Alternatives and their disposition

| Alternative | Decision |
| --- | --- |
| Add only science labels/prompts to TMax | Insufficient for dataset-grounded verification or controlled experiments |
| Keep a custom RL sandbox and convert to Harbor for evaluation | Superseded; one Harbor task/runtime path supports all attempts |
| Use continuous weighted scientific rewards | Superseded by the requested binary contract; metrics remain diagnostic |
| Use every experiment round as a Harbor step | Defer; one final verifier avoids aggregation and partial-completion ambiguity |
| Use an LLM judge as primary scientific ground truth | Use only for supplementary review; objective predicates determine reward |
| Generate arbitrary new sequences against a replay table | Unsupported; separate surrogate/prospective track required |
| Require a physical experiment for every rollout | Outside the initial cost/latency profile; use replay and explicit simulation first |

### 18.4 Definition of done

An engineer can choose a reviewed scientific family, compile multiple distinct source-grounded instances into normal Harbor tasks, execute references and learned agents with the same framework, reproduce binary results, and trace every observation and acceptance decision to its source and version.

A scientist can inspect the task card, public contract, family review, source provenance and diagnostic results and determine exactly what a pass establishes. A model researcher can distinguish known-family transfer, new-family transfer, benchmark exposure and infrastructure failures. The corpus can grow without weakening those properties.

## 19. Sources

### 19.1 Repository evidence

All repository links below pin the inspected revision. Function-level observations were checked in the local checkout. Links are provided for review; no claim of successful execution is implied.

| ID | Source |
| --- | --- |
| R01 | [TMax repository overview][R01] |
| R02 | [Task-generation orchestration and metadata][R02] |
| R03 | [Task taxonomy, sampler, prompt construction and image hints][R03] |
| R04 | [Generated final-verifier templates][R04] |
| R05 | [Generated initial-state tests][R05] |
| R06 | [Fixture materialisation and seed handling][R06] |
| R07 | [Apptainer definitions, image selection and build validation][R07] |
| R08 | [Generation-time interactive environment][R08] |
| R09 | [Vanillux environment, grading and reward parser][R09] |
| R10 | [Reward aggregation and passthrough verifier][R10] |
| R11 | [Environment config, reward validity and group advantages][R11] |
| R12 | [Environment/tool registry][R12] |
| R13 | [Rollout parsing, lifecycle and failure propagation][R13] |
| R14 | [Hugging Face task export][R14] |
| R15 | [Harbor conversion, test wrapper and resource settings][R15] |
| R16 | [Open Instruct task converter][R16] |
| R17 | [Task audit, repair and solvability workflow][R17] |
| R18 | [Historical hardened-corpus publication limitations][R18] |
| R19 | [Solution sampling][R19] |
| R20 | [Generation-time Vanillux solver][R20] |
| R21 | [Dataset/environment configuration normalisation][R21] |
| R22 | [Sandbox backend implementations][R22] |
| R23 | [Environment API and step-result contracts][R23] |
| R24 | [Existing TMax Harbor agent][R24] |
| R25 | [TMax dependency lock][R25] |

### 19.2 Primary scientific and data sources

| ID | Source | Use in this design |
| --- | --- | --- |
| D01 | [FLIP2 project and dataset descriptions][D01] | Engineering landscapes, provenance and split concepts |
| D02 | [FLIP2 data guide][D02] | CSV/validation semantics and reproducibility |
| D03 | [ProteinGym official repository][D03] | Assay-level mutation-effect data and resources |
| D04 | [SABIO-RK modernised-framework paper][D04] | Kinetic models, conditions and data access; published 5 November 2026 despite the title “in 2027” |
| D05 | [Polaris Biogen ADME dataset][D05] | Endpoints, transforms, missingness, licence and curation |
| D06 | [ChEMBL assay/activity documentation][D06] | Assay types, target confidence and activity interpretation |
| D07 | [ChEMBL official resource][D07] | Database scope and stated licence |
| D08 | [BindingDB information and provenance][D08] | Source-dependent records and licensing |
| D09 | [TDC ADMET benchmark group][D09] | Endpoint metrics and standard scaffold evaluation |
| D10 | [Open Targets bulk datasets][D10] | Versioned data access |
| D11 | [Open Targets licensing][D11] | Platform and source licence information |
| D12 | [Replogle Perturb-seq author-uploaded dataset metadata][D12] | Versioned experimental data, file checksums and licence |
| D13 | [Open Targets association scoring][D13] | Meaning of evidence aggregation |
| D14 | [ClinicalTrials.gov: database and results description][D14] | Registry context and aggregate-data limits |
| D15 | [AACT access and historical snapshots][D15] | Relational registry access |
| D16 | [ClinicalTrials.gov terms][D16] | Attribution, date, modification and use conditions |
| D17 | [rpact reference documentation][D17] | Reference statistical design and analysis capabilities |
| D18 | [Morris, White and Crowther: simulation-study methodology][D18] | ADEMP and Monte Carlo uncertainty |
| D19 | [ClinicalTrials.gov download guide][D19] | Public record/API acquisition |
| D20 | [DepMap staff guidance on changing data terms][D20] | Reason to review the exact release before making it a dependency |

Dataset selection and licences should be rechecked when the implementation pins its actual downloads. This document distinguishes an available source from an already validated and redistributable SciTMax pack.

[R01]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/README.md
[R02]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generate_tasks.py
[R03]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/task_template_gen.py
[R04]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/completion_test_gen.py
[R05]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/initial_state_test_gen.py
[R06]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/fixture_gen.py
[R07]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/apptainer_def_gen.py
[R08]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/env.py
[R09]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/environments/swerl_vanillux_sandbox.py
[R10]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/ground_truth_utils.py
[R11]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/data_loader.py
[R12]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/environments/tools/tools.py
[R13]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/vllm_utils.py
[R14]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/upload_to_hf.py
[R15]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/scripts/analyze/convert_to_harbor.py
[R16]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/scripts/data/convert_tmax_tasks.py
[R17]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/verify/README.md
[R18]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/scripts/data/README.md
[R19]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/sample_solutions.py
[R20]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/rl_data/generator/vanillux_solver.py
[R21]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/dataset_transformation.py
[R22]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/environments/backends.py
[R23]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/training/open-instruct/open_instruct/environments/base.py
[D01]: https://flip.protein.properties/
[D02]: https://github.com/J-SNACKKB/FLIP/blob/main/docs/data-guide.md
[D03]: https://github.com/OATML-Markslab/ProteinGym
[D04]: https://doi.org/10.1093/nar/gkag1118
[D05]: https://polarishub.io/datasets/biogen/adme-fang-v1
[D06]: https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/chembl-data-questions
[D07]: https://www.ebi.ac.uk/chembl/
[D08]: https://www.bindingdb.org/rwd/bind/info.jsp
[D09]: https://tdcommons.ai/benchmark/admet_group/overview/
[D10]: https://platform-docs.opentargets.org/data-access/datasets
[D11]: https://platform-docs.opentargets.org/licence
[D12]: https://api.figshare.com/v2/articles/20029387
[D13]: https://platform-docs.opentargets.org/associations
[D14]: https://www.clinicaltrials.gov/about-site/about-ctg
[D15]: https://aact.ctti-clinicaltrials.org/landing
[D16]: https://clinicaltrials.gov/terms-conditions
[D17]: https://docs.rpact.org/reference/rpact.html
[D18]: https://doi.org/10.1002/sim.8086
[D19]: https://clinicaltrials.gov/data-api/how-download-study-records
[D20]: https://forum.depmap.org/t/provide-an-open-endpoint-for-latest-version-retrieval/4652

### 19.3 Harbor and Terminal-Bench-Science evidence

The implementation links below pin the revisions listed at the start of the document. Current documentation is supplementary; the pinned source is authoritative for the inspected behavior.

| ID | Source | Use |
| --- | --- | --- |
| H01 | [Harbor separate-verifier documentation][H01] | Dedicated images, artifact transfer and sanitization |
| H02 | [Harbor task configuration models][H02] | Schema, artifacts, verifier collection hooks and resources |
| H03 | [Harbor Trial implementation][H03] | Factory, service hooks, phased collection and lifecycle |
| H04 | [Harbor Docker backend][H04] | Explicit Compose networking and service operations |
| H05 | [Harbor BaseAgent interface][H05] | Optional external policy harness |
| H06 | [Harbor Terminus2 agent][H06] | Built-in rollout collection option |
| H07 | [Harbor verifier and reward parser][H07] | Reward-file precedence and numerical parsing |
| H08 | [Harbor multi-step execution][H08] | Reward aggregation and completion behavior |
| H09 | [Harbor TrialResult][H09] | Reward validity |
| H10 | [Harbor job CLI][H10] | Native run options and repeated attempts |
| H11 | [Harbor rollout detail schema][H11] | Prompt/completion tokens, log probabilities and extra metadata |
| H12 | [Harbor single-step lifecycle][H12] | Main/sidecar collection and separate verification order |
| H13 | [Harbor error policies][H13] | Retry, grading and reward-validity classification |
| H14 | [Harbor artifact handler][H14] | Path mapping, sanitization and collision behavior |
| H15 | [Harbor job configuration][H15] | Explicit task catalogs and nonrecursive local discovery |
| B01 | [Terminal-Bench-Science contributor guide][B01] | Leaf structure, binary rewards and review requirements |
| B02 | [Terminal-Bench-Science task template][B02] | Current resource, namespace and network policies |
| B03 | [Protein active-learning task][B03] | Multi-round assay service and separate scientific verifier |
| B04 | [Active-learning source provenance][B04] | AMY_BACSU/FLIP2 campaign overlap and source rights |
| B05 | [Terminal-Bench-Science README][B05] | Repeated-oracle guidance and benchmark exclusion/canary |

[R24]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/Vanillux2Agent/agent.py
[R25]: https://github.com/hamishivi/tmax/blob/2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3/uv.lock
[H01]: https://docs.harborframework.com/tasks/separate-verifier
[H02]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/models/task/config.py
[H03]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/trial/trial.py
[H04]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/environments/docker/docker.py
[H05]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/agents/base.py
[H06]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/agents/terminus_2/terminus_2.py
[H07]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/verifier/verifier.py
[H08]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/trial/multi_step.py
[H09]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/models/trial/result.py
[H10]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/cli/jobs.py
[H11]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/models/agent/rollout_detail.py
[H12]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/trial/single_step.py
[H13]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/models/trial/error_policy.py
[H14]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/trial/artifact_handler.py
[H15]: https://github.com/harbor-framework/harbor/blob/cf4bd0043f4e3a91847edf1b799343caf74cf182/src/harbor/models/job/config.py
[B01]: https://github.com/harbor-framework/terminal-bench-science/blob/50cbed2961c727f85e5af38b0e4fb6b00a28eff0/CONTRIBUTING.md
[B02]: https://github.com/harbor-framework/terminal-bench-science/blob/50cbed2961c727f85e5af38b0e4fb6b00a28eff0/task-template.toml
[B03]: https://github.com/harbor-framework/terminal-bench-science/tree/50cbed2961c727f85e5af38b0e4fb6b00a28eff0/tasks/life-sciences/biology/protein-active-learning
[B04]: https://github.com/harbor-framework/terminal-bench-science/blob/50cbed2961c727f85e5af38b0e4fb6b00a28eff0/tasks/life-sciences/biology/protein-active-learning/authoring/provenance/DATA_PROVENANCE.md
[B05]: https://github.com/harbor-framework/terminal-bench-science/blob/50cbed2961c727f85e5af38b0e4fb6b00a28eff0/README.md
