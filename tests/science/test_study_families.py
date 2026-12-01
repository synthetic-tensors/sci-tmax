"""Scientific and adversarial checks for the two study families."""
import copy
import hashlib
import math
import unittest
from statistics import NormalDist

from scitmax.families import target, trial


class LedgerLab:
    """Deterministic in-memory stand-in for the HTTP contract, for pure-family tests."""
    def __init__(self, spec):
        self.spec = spec
        self.public = spec["public"]
        self.ledger = {"observations": [], "budget_used": 0.0, "rounds_used": 0}
        self.seen = {(x["candidate_id"], x["assay_id"]): x
                     for x in self.public["initial_observations"]}
        self.costs = {a["id"]: a.get("cost", 1) for a in self.public["assays"]}
        self.committed = {}

    def budget(self):
        return {"budget_total": self.spec["lab"]["budget"],
                "budget_used": self.ledger["budget_used"],
                "budget_remaining": self.spec["lab"]["budget"] - self.ledger["budget_used"],
                "rounds_used": self.ledger["rounds_used"],
                "max_rounds": self.spec["lab"]["max_rounds"],
                "max_batch_size": self.spec["lab"]["max_batch_size"]}

    def observe(self, experiments, *, hypothesis="", idempotency_key=None):
        if idempotency_key in self.committed:
            return self.committed[idempotency_key]
        assert len(experiments) <= self.spec["lab"]["max_batch_size"]
        assert self.ledger["rounds_used"] < self.spec["lab"]["max_rounds"]
        charge = sum(self.costs[x["assay_id"]] for x in experiments
                     if (x["candidate_id"], x["assay_id"]) not in self.seen)
        assert self.ledger["budget_used"] + charge <= self.spec["lab"]["budget"] + 1e-9
        self.ledger["budget_used"] += charge
        self.ledger["rounds_used"] += 1
        released = []
        for x in experiments:
            assert math.isfinite(x["prediction"]["mean"])
            key = (x["candidate_id"], x["assay_id"])
            if key not in self.seen:
                obs = copy.deepcopy(self.spec["private"]["outcomes"][key[0]][key[1]])
                obs["cost"] = self.costs[key[1]]
                obs["evidence_id"] = "E" + hashlib.sha256(f"{key[0]}:{key[1]}".encode()).hexdigest()[:16]
                obs["observation_id"] = obs["evidence_id"]
                self.seen[key] = obs
                self.ledger["observations"].append(obs)
            released.append(copy.deepcopy(self.seen[key]))
        self.committed[idempotency_key] = released
        return released


class TargetFamilyTests(unittest.TestCase):
    def test_fair_reference_across_scenarios(self):
        for seed in range(20):
            for difficulty in ("foundation", "standard", "challenge"):
                with self.subTest(seed=seed, difficulty=difficulty):
                    spec = target.build_instance(seed, difficulty=difficulty)
                    lab = LedgerLab(spec)
                    submission = target.reference(copy.deepcopy(spec["public"]), lab)
                    result = target.grade(spec, submission, lab.ledger)
                    self.assertTrue(result["passed"], result)
                    self.assertGreaterEqual(lab.ledger["rounds_used"], 3)

    def test_context_evidence_and_endpoint_failures(self):
        spec = target.build_instance(22)
        lab = LedgerLab(spec)
        submission = target.reference(spec["public"], lab)
        wrong_context = copy.deepcopy(submission)
        wrong_context["context_id"] = "unrelated-cell-context"
        self.assertFalse(target.grade(spec, wrong_context, lab.ledger)["passed"])
        fabricated = copy.deepcopy(submission)
        fabricated["recommendations"][0]["evidence_ids"] = ["made-up-evidence"]
        self.assertFalse(target.grade(spec, fabricated, lab.ledger)["passed"])
        false_ledger = copy.deepcopy(lab.ledger)
        false_ledger["observations"][0]["value"] = 999
        self.assertFalse(target.grade(spec, submission, false_ledger)["passed"])
        no_control = copy.deepcopy(lab.ledger)
        no_control["observations"] = [o for o in no_control["observations"] if o["candidate_id"] != "control-vehicle"]
        self.assertFalse(target.grade(spec, submission, no_control)["passed"])
        self.assertFalse(target.grade(spec, {}, {"observations": [], "budget_used": 0, "rounds_used": 0})["passed"])

    def test_initial_hits_do_not_count_as_new_confirmations(self):
        spec = target.build_instance(22)
        lab = LedgerLab(spec)
        submission = target.reference(spec["public"], lab)
        self.assertTrue(target.grade(spec, submission, lab.ledger)["passed"])
        initial_hit_spec = copy.deepcopy(spec)
        chosen = {r["candidate_id"] for r in submission["recommendations"]}
        initial_hit_spec["public"]["initial_observations"].extend(
            copy.deepcopy(o) for o in lab.ledger["observations"] if o["candidate_id"] in chosen)
        # Even an attempted replay of all known hit records cannot make the
        # recommendations new: novelty is relative to the initial candidate set.
        result = target.grade(initial_hit_spec, submission, lab.ledger)
        self.assertFalse(result["passed"])
        self.assertTrue(result["checks"]["endpoint_gates"])
        self.assertTrue(result["checks"]["evidence_references"])
        self.assertFalse(result["checks"]["new_acquisition"])
        self.assertEqual(result["metrics"]["newly_confirmed_candidates"], 0)

    def test_measured_pack_requires_real_available_endpoints(self):
        # These are synthetic unit-test fixtures exercising the measured adapter,
        # not a scientific data release or an assertion of real observations.
        simulated = target.build_instance(4)
        pack = {
            "schema_version": "scitmax.pack.v1", "family_id": target.FAMILY_ID,
            "source_id": "unit-test-only", "evidence_mode": "measured_replay",
            "provenance": {"source_url": "https://example.org/test-fixture",
                           "source_release": "test-only", "source_checksum": "unit-test-fixture",
                           "licence": "Test fixture; not real measurements"},
            "candidates": simulated["public"]["candidates"], "assays": simulated["public"]["assays"],
            "observations": [row for values in simulated["private"]["outcomes"].values() for row in values.values()],
            "context": simulated["public"]["context"], "success": simulated["public"]["success"],
        }
        real_shape = target.build_instance(42, pack=pack)
        self.assertEqual(real_shape["evidence_mode"], "measured_replay")
        self.assertEqual(real_shape["public"]["initial_observations"], [])
        lab = LedgerLab(real_shape)
        sub = target.reference(real_shape["public"], lab)
        self.assertTrue(target.grade(real_shape, sub, lab.ledger)["passed"])
        # Initial evidence is selected by seeded identities, not activity values.
        seeded = copy.deepcopy(pack)
        seeded["context"]["initial_count"] = 1
        first = target.build_instance(10, pack=seeded)
        second = target.build_instance(11, pack=seeded)
        self.assertEqual(first["public"]["initial_observations"], target.build_instance(10, pack=seeded)["public"]["initial_observations"])
        self.assertNotEqual(first["public"]["initial_observations"], second["public"]["initial_observations"])
        self.assertEqual(first["private"], second["private"])
        missing = copy.deepcopy(pack)
        missing["observations"] = [o for o in missing["observations"] if o["assay_id"] != "viability"]
        with self.assertRaises(ValueError):
            target.build_instance(42, pack=missing)
        one_endpoint = copy.deepcopy(missing)
        one_endpoint["assays"] = [a for a in one_endpoint["assays"] if a["id"] != "viability"]
        one_endpoint["success"]["endpoint_requirements"] = [x for x in one_endpoint["success"]["endpoint_requirements"] if x["assay_id"] != "viability"]
        one_endpoint["success"]["control_limits"] = [x for x in one_endpoint["success"]["control_limits"] if x["assay_id"] != "viability"]
        legitimate = target.build_instance(42, pack=one_endpoint)
        self.assertTrue(all("viability" not in rows for rows in legitimate["private"]["outcomes"].values()))
        wrong_units = copy.deepcopy(pack)
        wrong_units["observations"][0]["unit"] = "different-unit"
        with self.assertRaises(ValueError):
            target.build_instance(0, pack=wrong_units)

    def test_determinism_and_nontrivial_variation(self):
        self.assertEqual(target.build_instance(7), target.build_instance(7))
        self.assertNotEqual(target.build_instance(7)["private"], target.build_instance(8)["private"])
        self.assertNotIn("outcomes", target.build_instance(7)["public"])


class TrialFamilyTests(unittest.TestCase):
    def test_exact_normal_properties(self):
        design = {"n_control": 100, "n_treatment": 100, "analysis_sd": 1.0,
                  "critical_z": NormalDist().inv_cdf(0.975)}
        zero = trial.operating_characteristics(design, sigma=1, dropout=0, delta=0)
        self.assertAlmostEqual(zero["type1_error"], 0.025, places=13)
        self.assertAlmostEqual(zero["power"], zero["type1_error"], places=13)
        effect = trial.operating_characteristics(design, sigma=1, dropout=0, delta=0.5)
        self.assertAlmostEqual(effect["power"], 1 - NormalDist().cdf(NormalDist().inv_cdf(0.975) - 0.5 / math.sqrt(0.02)), places=13)
        wrong_sd = trial.operating_characteristics(design, sigma=1.3, dropout=0, delta=0.5)
        self.assertGreater(wrong_sd["type1_error"], 0.025)
        dropped = trial.operating_characteristics(design, sigma=1, dropout=0.2, delta=0.5)
        self.assertLess(dropped["power"], effect["power"])

    def test_fair_reference_across_scenarios(self):
        for seed in range(25):
            for difficulty in ("foundation", "standard", "challenge"):
                with self.subTest(seed=seed, difficulty=difficulty):
                    spec = trial.build_instance(seed, difficulty=difficulty)
                    lab = LedgerLab(spec)
                    submission = trial.reference(copy.deepcopy(spec["public"]), lab)
                    result = trial.grade(spec, submission, lab.ledger)
                    self.assertTrue(result["passed"], result)
                    self.assertGreaterEqual(result["metrics"]["development_designs"], 2)

    def test_always_reject_inflated_error_and_largest_n_fail(self):
        spec = trial.build_instance(17)
        lab = LedgerLab(spec)
        submission = trial.reference(spec["public"], lab)
        invalid = copy.deepcopy(submission)
        invalid["design"]["critical_z"] = 0
        self.assertFalse(trial.grade(spec, invalid, lab.ledger)["passed"])
        undeclared = copy.deepcopy(submission)
        undeclared["analysis_rule"] = "repeat-until-significant"
        self.assertFalse(trial.grade(spec, undeclared, lab.ledger)["passed"])
        candidates = spec["public"]["candidates"]
        bad = next(c for c in candidates if c["design"]["analysis_sd"] == spec["public"]["context"]["sigma_range"][0])
        bad_sub = copy.deepcopy(submission)
        bad_sub["design_id"], bad_sub["design"] = bad["id"], copy.deepcopy(bad["design"])
        graded = trial.grade(spec, bad_sub, lab.ledger)
        self.assertFalse(graded["checks"]["type1_error"])
        largest = max(candidates, key=lambda c: c["features"]["total_randomized"])
        large_sub = copy.deepcopy(submission)
        large_sub["design_id"], large_sub["design"] = largest["id"], copy.deepcopy(largest["design"])
        graded = trial.grade(spec, large_sub, lab.ledger)
        self.assertFalse(graded["checks"]["sample_size"])
        self.assertFalse(trial.grade(spec, {}, {"observations": [], "budget_used": 0, "rounds_used": 0})["passed"])

    def test_registry_is_context_not_measured_counterfactuals(self):
        with self.assertRaises(ValueError):
            trial.build_instance(1, pack={"evidence_mode": "measured_replay"})
        spec = trial.build_instance(1, pack={"evidence_mode": "simulation", "context": {
            "registry_context": {"study_id": "context-only-test", "cutoff": "2020-01-01"}}})
        self.assertEqual(spec["evidence_mode"], "simulation")
        self.assertIn("registry_context", spec["public"]["context"])

    def test_invalid_inputs_and_evidence(self):
        with self.assertRaises(ValueError):
            trial.build_instance(2, pack={"context": {"sigma_range": [-1, 2]}})
        with self.assertRaises(ValueError):
            trial.build_instance(2, pack={"context": {"patient_outcomes": [1, 2, 3]}})
        spec = trial.build_instance(2)
        lab = LedgerLab(spec)
        submission = trial.reference(spec["public"], lab)
        forged = copy.deepcopy(lab.ledger)
        forged["observations"][0]["value"] = float("nan")
        self.assertFalse(trial.grade(spec, submission, forged)["passed"])
        no_comparison = copy.deepcopy(lab.ledger)
        no_comparison["observations"] = [o for o in no_comparison["observations"] if o["candidate_id"] == submission["design_id"]]
        self.assertFalse(trial.grade(spec, submission, no_comparison)["checks"]["development_comparison"])
        only_known_size = copy.deepcopy(lab.ledger)
        only_known_size["observations"] = [o for o in only_known_size["observations"]
                                           if o["candidate_id"] == submission["design_id"] or o["assay_id"] == "total_randomized"]
        result = trial.grade(spec, submission, only_known_size)
        self.assertTrue(result["checks"]["final_design_evidence"])
        self.assertFalse(result["checks"]["development_comparison"])


if __name__ == "__main__":
    unittest.main()
