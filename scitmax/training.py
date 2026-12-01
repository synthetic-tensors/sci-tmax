"""Strict conversion of native Harbor trials into learner-consumable records.

The learner owns weight updates. This module launches Harbor Jobs and exports
binary terminal rewards with exact completion masks, never a second reward path.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

from .io import digest, read_json, write_json


class RolloutValidationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def native_trial_result(value):
    """Recompute reward_valid from Harbor's model and exception policies."""
    try:
        from harbor.models.trial.result import TrialResult
    except ImportError as exc:
        raise RuntimeError("Install pinned Harbor to validate native trial records.") from exc
    if isinstance(value, dict):
        verifier = value.get("verifier_result")
        rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
        if isinstance(rewards, dict) and any(isinstance(item, bool) for item in rewards.values()):
            raise RolloutValidationError("nonbinary_reward", "Boolean JSON rewards are not literal numeric 0/1 rewards")
    try:
        if isinstance(value, TrialResult):
            return value
        return TrialResult.model_validate(value)
    except (ValueError, TypeError) as exc:
        raise RolloutValidationError("invalid_harbor_result", "Record does not satisfy the native Harbor TrialResult schema") from exc


def binary_reward(result) -> int:
    result = native_trial_result(result)
    if not result.reward_valid:
        raise RolloutValidationError("invalid_reward", "Harbor marks this attempt unscored/invalid")
    rewards = result.verifier_result.rewards
    if set(rewards) != {"reward"}:
        raise RolloutValidationError("unexpected_reward_keys", "Expected one scalar reward from reward.txt")
    value = rewards["reward"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value not in (0, 1):
        raise RolloutValidationError("nonbinary_reward", "Scientific rewards must be exactly zero or one")
    return int(value)


def masked_turns(details: list[dict], *, require_logprobs: bool = True) -> tuple[list[dict], int]:
    """Keep per-turn contexts; train only that turn's newly emitted completion."""
    if not isinstance(details, list) or not details:
        raise RolloutValidationError("missing_tokens", "The agent/model backend did not supply rollout_details")
    segments, completion_count = [], 0
    for segment_index, detail in enumerate(details):
        if not isinstance(detail, dict):
            raise RolloutValidationError("invalid_tokens", "Each trajectory segment must be a mapping")
        prompts, completions = detail.get("prompt_token_ids"), detail.get("completion_token_ids")
        logprobs = detail.get("logprobs")
        if not isinstance(prompts, list) or not isinstance(completions, list) or len(prompts) != len(completions) or not completions:
            raise RolloutValidationError("invalid_tokens", "Prompt and completion turns must be nonempty aligned arrays")
        if require_logprobs and (not isinstance(logprobs, list) or len(logprobs) != len(completions)):
            raise RolloutValidationError("missing_logprobs", "RL requires exact per-completion policy log probabilities")
        turns = []
        for turn_index, (prompt, completion) in enumerate(zip(prompts, completions)):
            if (not isinstance(prompt, list) or not prompt or not isinstance(completion, list)
                    or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in prompt + completion)):
                raise RolloutValidationError("invalid_tokens", "Prompts must be nonempty and token IDs nonnegative integers")
            if not completion:
                continue
            probs = None
            if require_logprobs:
                probs = logprobs[turn_index]
                if (not isinstance(probs, list) or len(probs) != len(completion)
                        or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                   and math.isfinite(x) and x <= 1e-6 for x in probs)):
                    raise RolloutValidationError("invalid_logprobs", "Log probabilities must be finite and align with completion tokens")
            row = {"turn_index": turn_index, "prompt_token_ids": prompt,
                   "completion_token_ids": completion, "input_ids": prompt + completion,
                   "loss_mask": [0] * len(prompt) + [1] * len(completion)}
            if require_logprobs:
                row["completion_logprobs"] = probs
                # Finite zero placeholders make this directly tensorizable.
                # They are not inferred prompt probabilities: every such
                # position is excluded by both masks.
                row["old_logprobs"] = [0.0] * len(prompt) + probs
                row["logprob_mask"] = row["loss_mask"].copy()
                row["masked_logprob_fill_value"] = 0.0
            turns.append(row)
            completion_count += len(completion)
        if turns:
            segments.append({"segment_index": segment_index, "turns": turns})
    if not completion_count:
        raise RolloutValidationError("empty_completion", "No trainable policy completions were recorded")
    return segments, completion_count


def open_instruct_pack_inputs(records: list[dict], *, pack_length: int,
                              pad_token_id: int, model_step: int,
                              min_num_batches: int = 1) -> dict:
    """Map validated Harbor records to the copied learner's pack_sequences API.

    Each turn is a separate causal context. All turns of one trial retain the
    same rollout_sample_id, so sequence-level clipping and advantage assignment
    can identify the original episode. Terminal rewards remain one per episode;
    they are not duplicated into a new reward sample for each turn.
    """
    if (not records or not isinstance(records, list)
            or any(not isinstance(x, int) or isinstance(x, bool) for x in
                   (pack_length, pad_token_id, model_step, min_num_batches))
            or pack_length < 2 or pad_token_id < 0 or model_step < 0 or min_num_batches < 1):
        raise ValueError("A nonempty record list and valid packing/model-step integers are required")
    kwargs = {"queries": [], "responses": [], "masks": [], "vllm_logprobs": [],
              "rollout_sample_ids": [], "model_steps": [], "pack_length": pack_length,
              "pad_token_id": pad_token_id, "min_num_batches": min_num_batches,
              "mask_tool_use": True}
    episodes, seen, policy_identity, groups = [], set(), None, {}
    for episode_index, record in enumerate(records):
        if (not isinstance(record, dict) or record.get("schema_version") != "scitmax.rollout.v1"
                or record.get("mode") != "rl" or record.get("reward_valid") is not True
                or isinstance(record.get("reward"), bool) or record.get("reward") not in (0, 1)):
            raise RolloutValidationError("invalid_training_record", "Packing requires validated binary RL records")
        trial_id = record.get("harbor_trial_id")
        if not isinstance(trial_id, str) or not trial_id or trial_id in seen:
            raise RolloutValidationError("duplicate_trial", "Each Harbor trial must appear exactly once in a training batch")
        seen.add(trial_id)
        identity = tuple(record.get(key) for key in ("policy_version", "tokenizer_id", "chat_template_sha256"))
        if not all(isinstance(value, str) and value for value in identity):
            raise RolloutValidationError("missing_policy_identity", "Packing requires policy, tokenizer, and template identities")
        if policy_identity is None:
            policy_identity = identity
        elif identity != policy_identity:
            raise RolloutValidationError("mixed_policy_batch", "One learner batch must use one behavior-policy/tokenizer/template identity")
        task = record.get("task", {})
        if task.get("split") != "train":
            raise RolloutValidationError("heldout_task", "Evaluation trajectories cannot enter this learner adapter")
        group = record.get("group_id")
        lineage = (task.get("instance_id"), task.get("spec_sha256"), identity[0])
        if not isinstance(group, str) or not group or not all(lineage):
            raise RolloutValidationError("missing_lineage", "Sibling groups need immutable task and policy identities")
        if group in groups and groups[group] != lineage:
            raise RolloutValidationError("mixed_sibling_group", "A sibling group cannot mix different task instances or policies")
        groups[group] = lineage
        learning = record.get("learning", {})
        if learning.get("format") != "masked_turn_segments":
            raise RolloutValidationError("invalid_training_record", "Open-Instruct packing requires exact token segments")
        try:
            details = [{"prompt_token_ids": [turn["prompt_token_ids"] for turn in segment["turns"]],
                        "completion_token_ids": [turn["completion_token_ids"] for turn in segment["turns"]],
                        "logprobs": [turn["completion_logprobs"] for turn in segment["turns"]]}
                       for segment in learning["segments"]]
        except (KeyError, TypeError) as exc:
            raise RolloutValidationError("invalid_tokens", "Malformed learner token segments") from exc
        segments, count = masked_turns(details)
        if count != learning.get("trainable_token_count"):
            raise RolloutValidationError("token_count_mismatch", "Completion count no longer matches the validated trajectory")
        for segment in segments:
            for turn in segment["turns"]:
                if len(turn["input_ids"]) > pack_length:
                    raise RolloutValidationError("context_too_long", "A Harbor turn exceeds pack_length; silent truncation is not allowed")
                if pad_token_id in turn["input_ids"]:
                    # The existing learner strips pad IDs, which would change
                    # the exact sampled sequence if that ID is a real token.
                    raise RolloutValidationError("padding_token_in_trajectory", "Choose a pad token absent from these sampled tokens")
                kwargs["queries"].append(turn["prompt_token_ids"])
                kwargs["responses"].append(turn["completion_token_ids"])
                kwargs["masks"].append([1] * len(turn["completion_token_ids"]))
                kwargs["vllm_logprobs"].append(turn["completion_logprobs"])
                kwargs["rollout_sample_ids"].append(episode_index)
                kwargs["model_steps"].append(model_step)
        episodes.append({"rollout_sample_id": episode_index, "harbor_trial_id": trial_id,
                         "group_id": group, "reward": record["reward"],
                         "trainable_token_count": count})
    return {"pack_kwargs": kwargs, "episodes": episodes,
            "policy_version": policy_identity[0], "tokenizer_id": policy_identity[1],
            "chat_template_sha256": policy_identity[2]}


def pack_for_open_instruct(records: list[dict], *, advantages_by_trial: dict[str, float],
                           pack_length: int, pad_token_id: int, model_step: int,
                           min_num_batches: int = 1):
    """Call the existing learner packer and attach learner-computed advantages.

    Returns (PackedSequences, episode_metadata). The caller computes one
    advantage per Harbor episode from its sibling group, then supplies that
    mapping here. No rewards are recomputed and no weight update is performed.
    Install the copied training/open-instruct dependencies to use this function.
    """
    batch = open_instruct_pack_inputs(records, pack_length=pack_length, pad_token_id=pad_token_id,
                                     model_step=model_step, min_num_batches=min_num_batches)
    trial_ids = [episode["harbor_trial_id"] for episode in batch["episodes"]]
    if (not isinstance(advantages_by_trial, dict) or set(advantages_by_trial) != set(trial_ids)
            or any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
                   for value in advantages_by_trial.values())):
        raise ValueError("Supply exactly one finite learner-computed advantage for each Harbor trial")
    try:
        import torch
        from open_instruct.rl_utils import pack_sequences
    except ImportError as exc:
        raise RuntimeError("Install the copied Open-Instruct learner and its torch dependencies for tensor packing") from exc
    packed = pack_sequences(**batch["pack_kwargs"])
    episode_advantages = torch.tensor([advantages_by_trial[trial_id] for trial_id in trial_ids], dtype=torch.float32)
    packed.advantages = [torch.where(mask.bool(), episode_advantages.to(ids.device)[ids],
                                    torch.zeros_like(mask, dtype=torch.float32))
                         for ids, mask in zip(packed.rollout_sample_ids, packed.response_masks)]
    return packed, batch["episodes"]


def _task_lineage(result, task_manifest: dict | None) -> dict:
    manifest_binding = "provided_manifest"
    if task_manifest is None:
        path = result.config.task.path
        if path is None:
            raise RolloutValidationError("missing_lineage", "A compiled scientific instance manifest is required")
        manifest_path = path / "authoring/instance.json"
        try:
            task_manifest = read_json(manifest_path)
        except (OSError, ValueError) as exc:
            raise RolloutValidationError("missing_lineage", "Cannot read the compiled instance manifest for this task") from exc
        from .compiler import validate_task
        from harbor.models.task.task import Task
        try:
            validate_task(path, native_harbor=True)
            if Task(path).checksum != result.task_checksum:
                raise RolloutValidationError("task_changed", "Current task bytes differ from the recorded Harbor task checksum")
        except (OSError, ValueError) as exc:
            if isinstance(exc, RolloutValidationError):
                raise
            raise RolloutValidationError("task_changed", "The task package no longer passes immutable-source validation") from exc
        manifest_binding = "verified_task_checksum"
    keys = ("instance_id", "family_id", "family_version", "spec_sha256", "split", "evidence_mode")
    if any(not task_manifest.get(key) for key in keys):
        raise RolloutValidationError("missing_lineage", "Incomplete scientific task lineage")
    return {key: task_manifest[key] for key in keys} | {
        "harbor_task_checksum": result.task_checksum,
        "task_name": result.task_name,
        "task_path": str(result.config.task.path) if result.config.task.path else None,
        "generalization_track": task_manifest.get("generalization_track"),
        "difficulty": task_manifest.get("difficulty"),
        "manifest_binding": manifest_binding,
    }


def _text_sft(trial_dir: Path | None) -> dict:
    if trial_dir is None:
        raise RolloutValidationError("missing_trajectory", "Text SFT requires an explicit trusted trial directory")
    trajectory_path = trial_dir / "agent/trajectory.json"
    try:
        from harbor.models.trajectories.trajectory import Trajectory
        trajectory = Trajectory.model_validate_json(trajectory_path.read_text())
    except (OSError, ValueError, TypeError) as exc:
        raise RolloutValidationError("missing_trajectory", "No valid ATIF trajectory is available for explicit SFT export") from exc
    data = trajectory.model_dump(mode="json", exclude_none=True)
    if data.get("subagent_trajectories") or data.get("continued_trajectory_ref"):
        raise RolloutValidationError("nonlinear_sft", "Text SFT continuation/subagent assembly must be reviewed before export")
    trainable = [step["step_id"] for step in data["steps"]
                 if step["source"] == "agent" and not step.get("is_copied_context")
                 and step.get("llm_call_count") != 0]
    if not trainable:
        raise RolloutValidationError("empty_completion", "ATIF contains no new model-authored agent messages")
    return {"format": "harbor_atif_sft", "trajectory": data,
            "trainable_step_ids": trainable, "requires_tokenization": True,
            "note": "No policy log probabilities are inferred from text. Tokenize with the explicitly chosen learner template."}


def trial_to_record(raw, *, policy_version: str, tokenizer_id: str | None = None,
                    chat_template_sha256: str | None = None, mode: str = "rl",
                    task_manifest: dict | None = None, trial_dir: str | Path | None = None,
                    group_id: str | None = None, allow_evaluation: bool = False,
                    include_failed_sft: bool = False) -> dict:
    if mode not in ("rl", "sft"):
        raise ValueError("mode must be rl or sft")
    if not isinstance(policy_version, str) or not policy_version.strip():
        raise ValueError("An explicit immutable policy/checkpoint identity is required")
    result = native_trial_result(raw)
    reward = binary_reward(result)
    if result.step_results:
        raise RolloutValidationError("multistep_unsupported", "This binary training profile accepts single-step Harbor trials only")
    lineage = _task_lineage(result, task_manifest)
    if lineage["split"] != "train" and not allow_evaluation:
        raise RolloutValidationError("heldout_task", "Refusing to export a development/evaluation instance into training")
    metadata = result.agent_result.metadata if result.agent_result else {}
    metadata = metadata or {}
    observed_policy = metadata.get("policy_version")
    if observed_policy is not None and observed_policy != policy_version:
        raise RolloutValidationError("policy_mismatch", "Recorded agent policy differs from the requested learner checkpoint")
    if tokenizer_id is not None and metadata.get("tokenizer_id") not in (None, tokenizer_id):
        raise RolloutValidationError("tokenizer_mismatch", "Recorded tokenizer differs from the selected learner tokenizer")
    if chat_template_sha256 is not None and metadata.get("chat_template_sha256") is not None:
        recorded_template = metadata["chat_template_sha256"]
        if (not isinstance(recorded_template, str) or not isinstance(chat_template_sha256, str)
                or recorded_template.lower() != chat_template_sha256.lower()):
            raise RolloutValidationError("template_mismatch", "Recorded chat template differs from the selected learner template")
    tokenizer_id = tokenizer_id or metadata.get("tokenizer_id")
    chat_template_sha256 = chat_template_sha256 or metadata.get("chat_template_sha256")
    if mode == "rl":
        if not tokenizer_id or not isinstance(tokenizer_id, str):
            raise RolloutValidationError("missing_tokenizer_identity", "RL export needs the tokenizer/version identity")
        if (not isinstance(chat_template_sha256, str) or len(chat_template_sha256) != 64
                or any(c not in "0123456789abcdef" for c in chat_template_sha256.lower())):
            raise RolloutValidationError("missing_template_identity", "RL export needs the SHA-256 of the exact chat template")
    if mode == "sft" and reward == 0 and not include_failed_sft:
        raise RolloutValidationError("failed_sft", "SFT exports successful demonstrations by default")
    details = result.agent_result.rollout_details if result.agent_result else None
    if mode == "rl" or details:
        segments, completion_count = masked_turns(details, require_logprobs=mode == "rl")
        learning = {"format": "masked_turn_segments", "segments": segments,
                    "trainable_token_count": completion_count,
                    "causal_alignment": "Score token input_ids[t] from logits[t-1]; shift loss/logprob masks consistently.",
                    "reward_scope": "One terminal reward per trial; compute sibling advantage once, then apply it to that trial's completion tokens."}
    else:
        learning = _text_sft(Path(trial_dir).resolve() if trial_dir is not None else None)
    policy_hash = hashlib.sha256(policy_version.encode()).hexdigest()
    if result.config.job_id is not None:
        group_origin = {"native_job_id": str(result.config.job_id)}
    elif trial_dir is not None:
        group_origin = {"trusted_result_directory": str(Path(trial_dir).resolve().parent)}
    else:
        # Unknown siblings must not be silently grouped across unrelated runs.
        group_origin = {"single_trial": str(result.id)}
    record = {
        "schema_version": "scitmax.rollout.v1",
        "harbor_trial_id": str(result.id), "trial_name": result.trial_name,
        "task": lineage, "policy_version": policy_version,
        "policy_identity_sha256": policy_hash,
        "policy_identity_source": "agent_metadata" if observed_policy is not None else "caller_supplied_checkpoint_identity",
        "tokenizer_id": tokenizer_id, "chat_template_sha256": chat_template_sha256,
        "group_id": group_id or digest({"task": result.task_checksum, "policy": policy_version, **group_origin}),
        "group_origin": {"caller_group": group_id} if group_id else group_origin,
        "reward": reward, "reward_valid": True, "mode": mode, "learning": learning,
        "agent": {"name": result.agent_info.name, "version": result.agent_info.version,
                  "model": result.agent_info.model_info.model_dump(mode="json") if result.agent_info.model_info else None},
        "exception_types": [x.exception_type for x in result.recorded_exceptions()],
        "started_at": result.started_at.isoformat() if result.started_at else None,
        "finished_at": result.finished_at.isoformat() if result.finished_at else None,
    }
    if trial_dir is not None:
        receipt = Path(trial_dir) / "artifacts/state/finalized.json"
        if receipt.is_file():
            state = read_json(receipt)
            record["episode_nonce"] = state.get("episode_nonce")
            record["ledger_digest"] = state.get("ledger_sha256", state.get("ledger_digest"))
    return record


def discover_trial_results(inputs: list[str | Path]) -> list[Path]:
    """Find native result files without traversing policy-controlled artifacts."""
    found = []
    for supplied in inputs:
        path = Path(supplied).expanduser().resolve()
        if path.is_file():
            found.append(path)
            continue
        if not path.is_dir():
            raise FileNotFoundError(path)
        pending = [(path, 0)]
        while pending:
            directory, depth = pending.pop()
            result_path = directory / "result.json"
            if result_path.is_file():
                try:
                    data = read_json(result_path)
                except (OSError, ValueError):
                    found.append(result_path)
                    continue
                if "task_checksum" in data or "trial_name" in data:
                    found.append(result_path)
                    continue
            if depth < 2:
                pending.extend((child, depth + 1) for child in sorted(directory.iterdir())
                               if child.is_dir() and child.name not in ("agent", "verifier", "artifacts", "steps"))
    return sorted(set(found))


def export_rollouts(job_paths: list[str | Path] | str | Path, output_path: str | Path, *,
                    policy_version: str, tokenizer_id: str | None = None,
                    chat_template_sha256: str | None = None, mode: str = "rl",
                    strict: bool = False, allow_evaluation: bool = False,
                    include_failed_sft: bool = False) -> dict:
    paths = [job_paths] if isinstance(job_paths, (str, Path)) else job_paths
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records, skipped, seen = [], [], set()
    for path in discover_trial_results(paths):
        try:
            raw = read_json(path)
            result = native_trial_result(raw)
            if str(result.id) in seen:
                raise RolloutValidationError("duplicate_trial", "The same attempt cannot be counted twice")
            seen.add(str(result.id))
            record = trial_to_record(result, policy_version=policy_version, tokenizer_id=tokenizer_id,
                                     chat_template_sha256=chat_template_sha256, mode=mode,
                                     trial_dir=path.parent, allow_evaluation=allow_evaluation,
                                     include_failed_sft=include_failed_sft)
            records.append(record)
        except (RolloutValidationError, OSError, ValueError) as exc:
            skipped.append({"result_path": str(path), "reason": getattr(exc, "code", "invalid_result_file"),
                            "message": str(exc)})
    rejected_path = output_path.with_suffix(output_path.suffix + ".skipped.jsonl")
    rejected_path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in skipped))
    if strict and any(row["reason"] != "invalid_reward" for row in skipped):
        raise RolloutValidationError("rejected_rollouts", f"Invalid learning records found; inspect {rejected_path}")
    temp = output_path.with_name(output_path.name + ".tmp")
    temp.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records))
    temp.replace(output_path)
    summary = {"schema_version": "scitmax.rollout_export.v1", "output": str(output_path),
               "skipped_output": str(rejected_path), "exported": len(records), "skipped": len(skipped),
               "valid_zero_rewards": sum(row["reward"] == 0 for row in records),
               "valid_one_rewards": sum(row["reward"] == 1 for row in records),
               "mode": mode, "policy_version": policy_version}
    write_json(output_path.with_suffix(output_path.suffix + ".summary.json"), summary)
    return summary


class HarborRolloutProvider:
    """Learner-callable grouped attempts through the native Harbor Job lifecycle.

    The supplied policy identity stays fixed for one job. The model endpoint
    must serve that immutable checkpoint; a label cannot attest server weights.
    """
    def __init__(self, jobs_dir: str | Path, agent_config: dict, *, tokenizer_id: str,
                 chat_template_sha256: str, n_concurrent_trials: int = 4,
                 environment_config: dict | None = None):
        self.jobs_dir = Path(jobs_dir).expanduser().resolve()
        self.agent_config = dict(agent_config)
        self.tokenizer_id = tokenizer_id
        self.chat_template_sha256 = chat_template_sha256
        self.n_concurrent_trials = n_concurrent_trials
        self.environment_config = environment_config or {"type": "docker"}

    async def rollout(self, task_paths: list[str | Path], *, policy_version: str,
                      n_attempts: int = 4) -> dict:
        from .admission import load_job_config, execute_config
        if not task_paths:
            raise ValueError("At least one compiled task is required")
        if not isinstance(policy_version, str) or not policy_version.strip():
            raise ValueError("Specify the immutable policy version before scheduling")
        if not isinstance(n_attempts, int) or isinstance(n_attempts, bool) or n_attempts < 1:
            raise ValueError("n_attempts must be positive")
        batch_id = uuid4().hex
        agent = {**self.agent_config, "kwargs": dict(self.agent_config.get("kwargs", {}))}
        if agent.get("name") == "terminus-2":
            agent["kwargs"].update(collect_rollout_details=True, enable_summarize=False)
        config = load_job_config({
            "schema_version": 1, "job_name": f"science-rollout-{batch_id[:12]}",
            "jobs_dir": str(self.jobs_dir), "n_attempts": n_attempts,
            "n_concurrent_trials": self.n_concurrent_trials,
            "agents": [agent], "environment": self.environment_config,
            "retry": {"max_retries": 2, "include_exceptions": ["EnvironmentStartTimeoutError",
                      "RuntimeRequestError", "ApiRateLimitError", "ApiConnectionError", "NetworkConnectionError"]},
            "tasks": [{"path": str(Path(path).expanduser().resolve())} for path in task_paths],
        })
        manifests = {}
        expected_checksums = {}
        from harbor.models.task.task import Task
        for task in config.tasks:
            manifest = read_json(task.path / "authoring/instance.json")
            if manifest["split"] != "train":
                raise RolloutValidationError("heldout_task", "Training provider refuses held-out tasks")
            manifests[str(task.path)] = manifest
            expected_checksums[str(task.path)] = Task(task.path).checksum
        job, result = await execute_config(config)
        records, skipped = [], []
        for trial in result.trial_results:
            try:
                path = str(trial.config.task.path)
                if trial.task_checksum != expected_checksums[path]:
                    raise RolloutValidationError("task_changed", "A scheduled task changed during the rollout job")
                group = digest({"batch": batch_id, "instance": manifests[path]["instance_id"], "policy": policy_version})
                record = trial_to_record(
                    trial, policy_version=policy_version, tokenizer_id=self.tokenizer_id,
                    chat_template_sha256=self.chat_template_sha256, task_manifest=manifests[path],
                    group_id=group, trial_dir=Path(job.job_dir) / trial.trial_name,
                )
                record["task"]["manifest_binding"] = "verified_task_checksum"
                records.append(record)
            except RolloutValidationError as exc:
                skipped.append({"trial_id": str(trial.id), "reason": exc.code, "message": str(exc)})
        payload = {"schema_version": "scitmax.rollout_batch.v1", "batch_id": batch_id,
                   "job_dir": str(job.job_dir), "policy_version": policy_version,
                   "records": records, "skipped": skipped,
                   "native_stats": result.stats.model_dump(mode="json")}
        write_json(Path(job.job_dir) / "science-rollout-batch.json", payload)
        return payload

    async def run_group(self, task_paths: list[str | Path], *, policy_version: str,
                        n_attempts: int = 4) -> dict:
        return await self.rollout(task_paths, policy_version=policy_version, n_attempts=n_attempts)
