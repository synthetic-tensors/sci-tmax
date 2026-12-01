# Harbor rollout integration

The new scientific runtime is Harbor. `scitmax.admission` validates compiled
tasks and constructs native `JobConfig` objects; `scitmax.training` launches
jobs and exports learner records. The existing TMax/Open Instruct optimiser
source remains in the copied repository. This extension supplies a concrete
rollout boundary; it does not claim to have run a GPU training experiment.

## Native orchestration

```python
import asyncio
from scitmax.admission import run_job, admit_catalog

# Generated catalogs resolve their task paths against the corpus root.
report = asyncio.run(admit_catalog(
    "science/generated/catalogs/science.job.yaml",
    "science/admission",
    repeats=5,
))

# A normal policy job uses the same task directories and verifier.
result = asyncio.run(run_job("science/agent_job.json"))
```

Admission requires an actual valid oracle reward of 1 and valid no-op reward
of 0 on every configured repetition. A missing verifier result cannot count as
a successful negative control. Use `prepare_only=True` to validate and write
job configurations without claiming execution.

## Grouped learning

`HarborRolloutProvider` receives a fixed agent configuration and model
tokenizer/template identities, then runs repeated trials at immutable task
paths. Supply the policy checkpoint/version used to serve those completions.
Do not change the served policy while a synchronous on-policy group is running.
Call `await provider.run_group(task_paths, policy_version=checkpoint_id,
n_attempts=4)`; `rollout` is the equivalent method. The returned dictionary
contains `records`, `skipped`, `job_dir` and native Harbor statistics. A policy
identity is supplied by the caller or agent metadata; its recorded SHA-256 is
a hash of that identity string, not an attestation of the model server's weights.

The provider uses native Harbor Jobs, fresh service state for each trial and
the task's own binary verifier. It never calls a replacement local grader to
manufacture a learning reward.

## Result validation

A learning record is accepted only when:

1. The data validate as the pinned Harbor `TrialResult`.
2. Harbor's computed `reward_valid` is true.
3. The verifier exposes exactly one scalar `reward` with value 0 or 1.
4. The task identity/content and allowed training split remain valid.
5. The declared policy, tokenizer and chat-template identities are present.
6. Exact prompt/completion token arrays and completion log probabilities align.

Infrastructure attempts are excluded with their reason recorded. Valid zeros
remain training examples. Nonbinary or malformed records fail validation.
Success-only filtering is suitable for the explicit SFT export mode, not an
implicit modification of an RL batch.
Check `skipped` and the actual valid sibling count before group normalization;
`n_attempts=4` does not guarantee four scored trajectories. Never fill an
invalid attempt with reward zero. The collection backend and learner must also
agree on the sampling distribution represented by the log probabilities,
including temperature and other sampling transformations.

## Completion masks

Harbor rollout details contain full per-turn prompts. Some earlier completions
therefore reappear inside later prompts. Each exported turn has a zero mask for
the prompt and a one mask for its newly generated completion. Do not train on
the repeated context as if it were a new action.

`old_logprobs` are numeric and aligned with the exported token positions.
Prompt positions contain placeholder zeros only where the loss mask is zero;
no unavailable policy log probability is invented. Apply the learner's normal
causal next-token shift consistently to tokens, masks and old log probabilities.
See `masked_turns` and its regression tests before adapting a tensor collator.

## Existing Open-Instruct learner adapter

The copied consumer is `training/open-instruct/open_instruct/rl_utils.py`.
Install that learner's dependencies and make `open_instruct` importable in the
same environment as `scitmax`; installing SciTMax alone does not install Torch
or the distributed training stack. The adapter calls the existing
`pack_sequences` function. It does not replace the optimizer or install a new
training loop.

```python
from scitmax.training import open_instruct_pack_inputs, pack_for_open_instruct

def inspect_batch(records, *, pack_length, pad_token_id, model_step):
    # Standard-library conversion; does not import Torch or run a model.
    return open_instruct_pack_inputs(
        records,
        pack_length=pack_length,
        pad_token_id=pad_token_id,
        model_step=model_step,
        min_num_batches=1,
    )

def collate_batch(records, advantages_by_trial, *, pack_length,
                  pad_token_id, model_step, min_num_batches=1):
    # advantages_by_trial: {harbor_trial_id: finite learner-computed advantage}
    packed, episodes = pack_for_open_instruct(
        records,
        advantages_by_trial=advantages_by_trial,
        pack_length=pack_length,
        pad_token_id=pad_token_id,
        model_step=model_step,
        min_num_batches=min_num_batches,
    )
    return packed, episodes
```

Pass `batch["records"]` from the provider, or validated RL records from
`export_rollouts`. `inspect_batch` returns `pack_kwargs` for the existing
packer and `episodes`, with one binary reward and group ID per Harbor trial.
The learner computes each episode's advantage using its intended algorithm and
same-task sibling group, then supplies exactly one finite value per trial to
`collate_batch`. Every turn of that trial shares its `rollout_sample_id` and
advantage. Only newly generated completion tokens receive supervision; prior
completions repeated in later prompts stay masked. Do not treat the turns as
independent reward samples or use the packer's per-context boundaries to
recompute episode returns.

`packed` is the existing learner's `PackedSequences` object with
`advantages` populated; `episodes` preserves the reward/group metadata.
The existing GRPO/DPPO consumer applies the causal shift to masks and rollout
log probabilities with `[:, 1:]`. The adapter does not perform that shift a
second time. The learner remains responsible for its normal collation,
device/distributed handling, loss calculation and checkpoint updates.

The adapter rejects held-out tasks, duplicate trials, mixed policy/tokenizer/
template identities, inconsistent sibling groups, turns longer than
`pack_length`, and actual sampled tokens equal to `pad_token_id` that the
existing packer would otherwise delete. Choose the real tokenizer's padding
configuration accordingly; no silent truncation or token substitution occurs.
Use `model_step` for the actual served checkpoint's training step.

The pure conversion and mask/episode mapping are tested. The Torch-dependent
packer invocation and model weight updates were not executed in the authoring
workspace; follow the execution record in [VALIDATION.md](VALIDATION.md).

## Explicit text SFT

ATIF text can support explicit SFT demonstrations. It is insufficient for an
RL loss requiring exact sampling-policy probabilities. If the selected
provider lacks token/log-probability support, change the collection backend or
use SFT mode; do not estimate hidden probabilities from text.

## Curriculum and scientific evidence

Use `foundation`, `standard` and `challenge` configurations and adjust family
sampling based on training/development performance. All-zero or all-one groups
offer little outcome contrast for group-relative methods. Preserve binary
rewards while adjusting meaningful difficulty and demonstration coverage.

The generated family metrics, acquisition cost and prediction diagnostics are
available for audits. They are not undeclared auxiliary rewards.

Source-data overlap and independent campaign counts matter more than raw
instance count for evaluation. Keep final evaluation separate from curriculum
selection and do not describe the small measured starter packs as an already
validated test of adaptive scientific reasoning.

