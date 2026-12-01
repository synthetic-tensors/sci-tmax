"""Native Harbor result validation and learner masking contracts."""
import asyncio
import copy
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from scitmax.training import (RolloutValidationError, binary_reward, discover_trial_results,
                             export_rollouts, masked_turns, native_trial_result,
                             open_instruct_pack_inputs, trial_to_record)

HAS_HARBOR = importlib.util.find_spec("harbor") is not None


def payload(path, reward=1, *, agent="terminus-2"):
    return {
        "schema_version": 1, "id": str(uuid4()), "task_name": "scitmax/test-instance",
        "trial_name": "test-trial", "trial_uri": Path(path).as_uri(),
        "task_id": {"path": str(path)}, "task_checksum": "a" * 64,
        "config": {"task": {"path": str(path)}, "agent": {"name": agent},
                   "environment": {"type": "docker"}},
        "agent_info": {"name": agent, "version": "unit-test"},
        "verifier_result": {"rewards": {"reward": reward}},
        "agent_result": {
            "rollout_details": [{
                "prompt_token_ids": [[10, 11], [10, 11, 20, 21, 30, 31]],
                "completion_token_ids": [[20, 21], [40]],
                "logprobs": [[-0.4, -0.6], [-0.2]],
            }],
            "metadata": {"policy_version": "checkpoint-7", "tokenizer_id": "test-tokenizer@v1",
                         "chat_template_sha256": "b" * 64},
        },
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


MANIFEST = {"instance_id": "test-instance", "family_id": "target_evidence_to_experiment",
            "family_version": "1.0.0", "spec_sha256": "c" * 64, "split": "train",
            "evidence_mode": "simulation"}


class TokenMaskTests(unittest.TestCase):
    def test_prior_prompt_completions_are_not_trained_twice(self):
        detail = payload(Path("/tmp/science-test"))["agent_result"]["rollout_details"]
        segments, count = masked_turns(detail)
        self.assertEqual(count, 3)
        turns = segments[0]["turns"]
        self.assertEqual(turns[0]["loss_mask"], [0, 0, 1, 1])
        self.assertEqual(turns[1]["loss_mask"], [0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(sum(sum(turn["loss_mask"]) for turn in turns), 3)
        self.assertEqual(turns[1]["old_logprobs"], [0.0] * 6 + [-0.2])
        self.assertEqual(turns[1]["logprob_mask"], [0] * 6 + [1])
        self.assertTrue(all(math.isfinite(x) for x in turns[1]["old_logprobs"]))

    def test_token_and_logprob_errors(self):
        detail = payload(Path("/tmp/science-test"))["agent_result"]["rollout_details"]
        missing = copy.deepcopy(detail)
        del missing[0]["logprobs"]
        with self.assertRaises(RolloutValidationError):
            masked_turns(missing)
        misaligned = copy.deepcopy(detail)
        misaligned[0]["logprobs"][0] = [-0.4]
        with self.assertRaises(RolloutValidationError):
            masked_turns(misaligned)
        nonfinite = copy.deepcopy(detail)
        nonfinite[0]["logprobs"][0][0] = float("nan")
        with self.assertRaises(RolloutValidationError):
            masked_turns(nonfinite)
        boolean = copy.deepcopy(detail)
        boolean[0]["completion_token_ids"][0][0] = True
        with self.assertRaises(RolloutValidationError):
            masked_turns(boolean)
        empty_prompt = copy.deepcopy(detail)
        empty_prompt[0]["prompt_token_ids"][0] = []
        with self.assertRaises(RolloutValidationError):
            masked_turns(empty_prompt)

    def test_existing_learner_input_preserves_episode_and_new_token_identity(self):
        segments, count = masked_turns(payload(Path("/tmp/science-test"))["agent_result"]["rollout_details"])
        record = {"schema_version": "scitmax.rollout.v1", "mode": "rl", "reward_valid": True,
                  "harbor_trial_id": "trial-a", "reward": 1, "policy_version": "checkpoint-7",
                  "tokenizer_id": "test-tokenizer@v1", "chat_template_sha256": "b" * 64,
                  "group_id": "siblings", "task": MANIFEST,
                  "learning": {"format": "masked_turn_segments", "segments": segments,
                               "trainable_token_count": count}}
        sibling = copy.deepcopy(record)
        sibling.update(harbor_trial_id="trial-b", reward=0)
        batch = open_instruct_pack_inputs([record, sibling], pack_length=16, pad_token_id=0, model_step=7)
        inputs = batch["pack_kwargs"]
        self.assertEqual(inputs["rollout_sample_ids"], [0, 0, 1, 1])
        self.assertEqual(inputs["model_steps"], [7, 7, 7, 7])
        self.assertEqual(inputs["queries"][1], [10, 11, 20, 21, 30, 31])
        self.assertEqual(inputs["responses"], [[20, 21], [40], [20, 21], [40]])
        self.assertEqual(sum(sum(mask) for mask in inputs["masks"]), 6)
        self.assertEqual([episode["reward"] for episode in batch["episodes"]], [1, 0])
        self.assertTrue(inputs["mask_tool_use"])
        with self.assertRaises(RolloutValidationError):
            open_instruct_pack_inputs([record], pack_length=6, pad_token_id=0, model_step=7)
        with self.assertRaises(RolloutValidationError):
            open_instruct_pack_inputs([record], pack_length=16, pad_token_id=20, model_step=7)
        wrong_sibling = copy.deepcopy(sibling)
        wrong_sibling["task"]["instance_id"] = "different-scientific-instance"
        with self.assertRaises(RolloutValidationError):
            open_instruct_pack_inputs([record, wrong_sibling], pack_length=16, pad_token_id=0, model_step=7)
        changed_policy = copy.deepcopy(sibling)
        changed_policy["policy_version"] = "checkpoint-8"
        with self.assertRaises(RolloutValidationError):
            open_instruct_pack_inputs([record, changed_policy], pack_length=16, pad_token_id=0, model_step=7)

    def test_discovery_does_not_read_agent_forged_trial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial_path = root / "job" / "trial"
            trial_path.mkdir(parents=True)
            (root / "job" / "result.json").write_text('{"n_total_trials":1}')
            (trial_path / "result.json").write_text(json.dumps(payload(trial_path)))
            fake = trial_path / "artifacts" / "forged"
            fake.mkdir(parents=True)
            (fake / "result.json").write_text(json.dumps(payload(fake)))
            self.assertEqual(discover_trial_results([root]), [trial_path / "result.json"])


@unittest.skipUnless(HAS_HARBOR, "Install pinned Harbor to validate native result models")
class HarborResultTests(unittest.TestCase):
    def test_valid_zero_is_preserved_and_infrastructure_is_invalid(self):
        raw = payload(Path("/tmp/science-test"), reward=0)
        self.assertEqual(binary_reward(raw), 0)
        record = trial_to_record(raw, policy_version="checkpoint-7", task_manifest=MANIFEST)
        self.assertEqual(record["reward"], 0)
        self.assertEqual(record["learning"]["trainable_token_count"], 3)
        broken = copy.deepcopy(raw)
        broken["reward_valid"] = True  # Serialized field cannot override native policy.
        broken["exception_info"] = {
            "exception_type": "VerifierTimeoutError", "exception_message": "timeout",
            "exception_traceback": "", "occurred_at": datetime.now(timezone.utc).isoformat()}
        self.assertFalse(native_trial_result(broken).reward_valid)
        with self.assertRaises(RolloutValidationError) as caught:
            binary_reward(broken)
        self.assertEqual(caught.exception.code, "invalid_reward")

    def test_nonbinary_and_missing_rewards_are_rejected(self):
        for reward in (0.25, 2, -1, float("nan"), float("inf"), True):
            with self.subTest(reward=reward):
                with self.assertRaises(RolloutValidationError):
                    binary_reward(payload(Path("/tmp/science-test"), reward=reward))
        raw = payload(Path("/tmp/science-test"))
        raw["verifier_result"] = None
        with self.assertRaises(RolloutValidationError):
            binary_reward(raw)
        raw["verifier_result"] = {"rewards": {"reward": 1, "accuracy": 0.9}}
        with self.assertRaises(RolloutValidationError):
            binary_reward(raw)

    def test_policy_tokens_and_holdout_validation(self):
        raw = payload(Path("/tmp/science-test"))
        with self.assertRaises(RolloutValidationError):
            trial_to_record(raw, policy_version="wrong-policy", task_manifest=MANIFEST)
        with self.assertRaises(RolloutValidationError):
            trial_to_record(raw, policy_version="checkpoint-7", task_manifest=MANIFEST, tokenizer_id="wrong-tokenizer")
        with self.assertRaises(RolloutValidationError):
            trial_to_record(raw, policy_version="checkpoint-7", task_manifest={**MANIFEST, "split": "eval"})
        missing = copy.deepcopy(raw)
        missing["agent_result"]["rollout_details"][0].pop("logprobs")
        with self.assertRaises(RolloutValidationError):
            trial_to_record(missing, policy_version="checkpoint-7", task_manifest=MANIFEST)

    def test_sft_fallback_is_explicit_and_no_logprobs_invented(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = payload(root)
            raw["agent_result"]["rollout_details"] = None
            (root / "agent").mkdir()
            (root / "agent/trajectory.json").write_text(json.dumps({
                "schema_version": "ATIF-v1.8", "agent": {"name": "test", "version": "1"},
                "steps": [{"step_id": 1, "source": "user", "message": "Investigate the supplied assay."},
                          {"step_id": 2, "source": "agent", "message": "The acquired evidence supports the submitted candidates."}],
            }))
            record = trial_to_record(raw, mode="sft", policy_version="checkpoint-7",
                                     task_manifest=MANIFEST, trial_dir=root)
            self.assertEqual(record["learning"]["format"], "harbor_atif_sft")
            self.assertNotIn("old_logprobs", json.dumps(record["learning"]))
            with self.assertRaises(RolloutValidationError):
                trial_to_record(raw, mode="rl", policy_version="checkpoint-7", task_manifest=MANIFEST, trial_dir=root)

    def test_admission_requires_oracle_one_nop_zero(self):
        from scitmax.admission import summarize_admission
        path = Path("/tmp/science-test")
        expected = {"test-instance": {"path": str(path), "family_id": MANIFEST["family_id"]}}
        oracle = payload(path, reward=1, agent="oracle")
        nop = payload(path, reward=0, agent="nop")
        self.assertTrue(summarize_admission([oracle, nop], expected, 1)["accepted"])
        self.assertFalse(summarize_admission([oracle, oracle, nop, nop], expected, 2)["accepted"])
        self.assertFalse(summarize_admission([oracle], expected, 1)["accepted"])
        nop["verifier_result"]["rewards"]["reward"] = 1
        self.assertFalse(summarize_admission([oracle, nop], expected, 1)["accepted"])

    def test_native_job_config_is_valid_and_artifact_override_rejected(self):
        from scitmax.admission import load_job_config
        cfg = {"schema_version": 1, "agents": [{"name": "oracle"}],
               "environment": {"type": "docker"}, "tasks": [{"path": "/tmp/example-task"}]}
        model = load_job_config(cfg, validate_tasks=False)
        self.assertEqual(str(model.tasks[0].path), "/tmp/example-task")
        with self.assertRaises(ValueError):
            load_job_config({**cfg, "artifacts": ["/state"]}, validate_tasks=False)

    def test_export_preserves_zero_excludes_infrastructure_and_detects_task_mutation(self):
        from harbor.models.task.task import Task
        from scitmax.compiler import build_spec, compile_task
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = compile_task(build_spec("trial", seed=123), root / "compiled")
            job = root / "jobs" / "test-job"
            job.mkdir(parents=True)
            (job / "result.json").write_text('{"n_total_trials":2}')
            for index in range(2):
                directory = job / f"trial-{index}"
                directory.mkdir()
                raw = payload(task, reward=0)
                raw["task_checksum"] = Task(task).checksum
                raw["trial_name"] = directory.name
                raw["trial_uri"] = directory.as_uri()
                if index:
                    raw["exception_info"] = {
                        "exception_type": "VerifierTimeoutError", "exception_message": "timeout",
                        "exception_traceback": "", "occurred_at": datetime.now(timezone.utc).isoformat()}
                (directory / "result.json").write_text(json.dumps(raw))
            output = root / "rollouts.jsonl"
            summary = export_rollouts([job], output, policy_version="checkpoint-7", strict=True)
            self.assertEqual(summary["exported"], 1)
            self.assertEqual(summary["valid_zero_rewards"], 1)
            self.assertEqual(summary["skipped"], 1)
            exported = json.loads(output.read_text())
            self.assertEqual(exported["task"]["manifest_binding"], "verified_task_checksum")
            (task / "instruction.md").write_text("Changed after the trial.")
            changed = export_rollouts([job], root / "changed.jsonl", policy_version="checkpoint-7")
            self.assertEqual(changed["exported"], 0)
            skipped = [json.loads(line) for line in Path(changed["skipped_output"]).read_text().splitlines()]
            self.assertIn("task_changed", {row["reason"] for row in skipped})


if __name__ == "__main__":
    unittest.main()
