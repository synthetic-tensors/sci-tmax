"""Scientific success/anti-fabrication tests independent of Harbor orchestration."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import unittest

from scitmax.families import compound, enzyme, protein
from scitmax.families.molecular_helpers import (
    SUBMISSION_SCHEMA, canonical_observation, digest, diverse_selection,
    feature_eligible, row_rank, vector, within,
)


class FakeLab:
    """Enforces cost/availability/forecast rules; the learner sees no spec field."""

    def __init__(self, spec):
        self._spec = copy.deepcopy(spec)
        self._assays = {a["id"]: a for a in spec["public"]["assays"]}
        self._seen = {(r["candidate_id"], r["assay_id"]) for r in spec["public"]["initial_observations"]}
        self._observations = []
        self._commits = []
        self._cost = 0.0
        self._rounds = 0

    def describe(self):
        return {**copy.deepcopy(self._spec["public"]), "lab": copy.deepcopy(self._spec["lab"]), "instance_id": self._spec["instance_id"], "family_id": self._spec["family_id"], "evidence_mode": self._spec["evidence_mode"], "provenance": self._spec["provenance"]}

    def budget(self):
        return {"budget_remaining": self._spec["lab"]["budget"] - self._cost, "budget_used": self._cost, "rounds_used": self._rounds, "max_rounds": self._spec["lab"]["max_rounds"]}

    def observe(self, experiments, *, hypothesis="", idempotency_key=None):
        if len(experiments) > self._spec["lab"]["max_batch_size"] or self._rounds >= self._spec["lab"]["max_rounds"]:
            raise ValueError("Round or batch limit.")
        cost = 0.0
        for experiment in experiments:
            cid, aid = experiment["candidate_id"], experiment["assay_id"]
            if aid not in self._spec["private"]["outcomes"].get(cid, {}):
                raise ValueError("Unavailable observation.")
            prediction = experiment["prediction"]["mean"]
            if isinstance(prediction, bool) or not isinstance(prediction, (int, float)) or not math.isfinite(prediction):
                raise ValueError("A finite pre-result prediction is required.")
            if (cid, aid) not in self._seen:
                cost += self._assays[aid]["cost"]
        if self._cost + cost > self._spec["lab"]["budget"] + 1e-9:
            raise ValueError("Budget exceeded.")
        result = []
        self._rounds += 1
        self._commits.append({"experiments": copy.deepcopy(experiments), "hypothesis": hypothesis, "idempotency_key": idempotency_key})
        for experiment in experiments:
            cid, aid = experiment["candidate_id"], experiment["assay_id"]
            charge = self._assays[aid]["cost"] if (cid, aid) not in self._seen else 0.0
            record = canonical_observation(self._spec, cid, aid, cost=charge)
            record["evidence_id"] = "e_" + digest([cid, aid])
            self._cost += charge
            self._seen.add((cid, aid))
            self._observations.append(record)
            result.append(copy.deepcopy(record))
        return result

    def history(self):
        return {"observations": copy.deepcopy(self._observations), "commits": copy.deepcopy(self._commits), "budget_used": self._cost, "rounds_used": self._rounds, "closed": True, "health": "healthy", "instance_id": self._spec["instance_id"], "episode_nonce": "unit-test", "finish": {"submission.json": "0" * 64}}


class MolecularFamilyTests(unittest.TestCase):
    families = (enzyme, protein, compound)

    def run_reference(self, family, seed=0, difficulty="standard", pack=None):
        spec = family.build_instance(seed, pack, difficulty)
        lab = FakeLab(spec)
        public = lab.describe()
        self.assertNotIn("private", public)
        self.assertNotIn("seed", public)
        submission = family.reference(public, lab)
        grade = family.grade(spec, submission, lab.history())
        return spec, lab, submission, grade

    def test_reference_passes_varied_instances(self):
        for family in self.families:
            for difficulty in ("easy", "standard", "hard"):
                for seed in (0, 7, 19):
                    with self.subTest(family=family.FAMILY_ID, difficulty=difficulty, seed=seed):
                        spec, lab, submission, grade = self.run_reference(family, seed, difficulty)
                        self.assertTrue(grade["passed"], grade)
                        self.assertGreater(lab.history()["rounds_used"], 1)
                        self.assertLessEqual(lab.history()["budget_used"], spec["lab"]["budget"])
                        self.assertEqual(len(submission["recommendations"]), spec["public"]["success"]["required_count"])

    def test_generation_is_repeatable_and_different_seeds_change_worlds(self):
        for family in self.families:
            self.assertEqual(family.build_instance(3), family.build_instance(3))
            a, b = family.build_instance(3), family.build_instance(4)
            self.assertNotEqual(a["provenance"]["source_checksum"], b["provenance"]["source_checksum"])
            self.assertEqual(a["evidence_mode"], "simulation")
            self.assertTrue(a["provenance"]["generated"])
            json.dumps(a, allow_nan=False)

    def test_difficulty_aliases_match_catalog_names(self):
        for family in self.families:
            self.assertEqual(family.build_instance(0, difficulty="foundation"), family.build_instance(0, difficulty="easy"))
            self.assertEqual(family.build_instance(0, difficulty="challenge"), family.build_instance(0, difficulty="hard"))
            self.assertEqual(family.build_instance(0, difficulty="foundation")["public"]["context"]["difficulty"], "foundation")

    def test_initial_evidence_alone_and_empty_submission_fail(self):
        for family in self.families:
            spec = family.build_instance(2)
            lab = FakeLab(spec)
            observed = {(r["candidate_id"], r["assay_id"]): r for r in spec["public"]["initial_observations"]}
            self.assertEqual(diverse_selection(spec["public"], observed), [])
            submission = {"schema_version": SUBMISSION_SCHEMA, "recommendations": [], "reasoning": "No experiments were run."}
            self.assertFalse(family.grade(spec, submission, lab.history())["passed"])

    def test_all_negative_evidence_and_budget_gates(self):
        for family in self.families:
            spec, lab, submission, good = self.run_reference(family)
            self.assertTrue(good["passed"])
            ledger = lab.history()
            mutations = []
            bad = copy.deepcopy(submission)
            bad["recommendations"][0]["evidence"][0]["value"] += 0.5
            mutations.append(("fabricated value", bad, ledger))
            bad = copy.deepcopy(submission)
            bad["recommendations"][0]["evidence"][0]["source_record_id"] = "fabricated-source"
            mutations.append(("fabricated provenance", bad, ledger))
            bad = copy.deepcopy(submission)
            bad["recommendations"][0]["evidence"][0]["unit"] = "wrong-unit"
            mutations.append(("wrong unit", bad, ledger))
            bad = copy.deepcopy(submission)
            bad["recommendations"][0]["evidence"][0]["value"] = math.nan
            mutations.append(("NaN", bad, ledger))
            bad = copy.deepcopy(submission)
            bad["recommendations"][0]["evidence"][0]["value"] = True
            mutations.append(("boolean value", bad, ledger))
            bad = copy.deepcopy(submission)
            bad["recommendations"][0]["candidate_id"] = "unknown-candidate"
            mutations.append(("unknown identity", bad, ledger))
            bad = copy.deepcopy(submission)
            bad["recommendations"][1] = copy.deepcopy(bad["recommendations"][0])
            mutations.append(("duplicate candidate", bad, ledger))
            bad = copy.deepcopy(submission)
            bad["recommendations"][0]["evidence"].pop()
            mutations.append(("missing endpoint", bad, ledger))
            bad = copy.deepcopy(ledger)
            bad["budget_used"] = spec["lab"]["budget"] + 1
            mutations.append(("over budget", submission, bad))
            bad = copy.deepcopy(ledger)
            bad["rounds_used"] = spec["lab"]["max_rounds"] + 1
            mutations.append(("over rounds", submission, bad))
            bad = copy.deepcopy(ledger)
            bad["observations"] = []
            mutations.append(("unacquired truth", submission, bad))
            bad = copy.deepcopy(ledger)
            bad["observations"][0]["value"] += 0.5
            mutations.append(("forged ledger", submission, bad))
            for label, candidate_submission, candidate_ledger in mutations:
                with self.subTest(family=family.FAMILY_ID, mutation=label):
                    self.assertFalse(family.grade(spec, candidate_submission, candidate_ledger)["passed"])

    def test_protein_upper_bound_is_enforced(self):
        spec, lab, submission, grade = self.run_reference(protein)
        public = spec["public"]
        upper = public["success"]["assay_bounds"]["melting_temperature"]["upper"]
        cid = next(cid for cid, row in spec["private"]["outcomes"].items() if row["melting_temperature"]["value"] > upper)
        # Acquire an authentic but scientifically unsuitable candidate.
        record = lab.observe([{"candidate_id": cid, "assay_id": "melting_temperature", "prediction": {"mean": 70}}])[0]
        submission["recommendations"][0] = {"candidate_id": cid, "evidence": [{k: record[k] for k in ("assay_id", "source_record_id", "value", "unit")}]}
        result = protein.grade(spec, submission, lab.history())
        self.assertFalse(result["checks"]["endpoint_and_feature_constraints"])
        self.assertFalse(result["passed"])

    def test_compound_missingness_and_unequal_costs(self):
        spec = compound.build_instance(0)
        public = spec["public"]
        self.assertGreater(len({a["cost"] for a in public["assays"]}), 1)
        incomplete = next(c for c in public["candidates"] if len(c["available_assays"]) < len(public["assays"]))
        missing = next(a["id"] for a in public["assays"] if a["id"] not in incomplete["available_assays"])
        with self.assertRaises(ValueError):
            FakeLab(spec).observe([{"candidate_id": incomplete["id"], "assay_id": missing, "prediction": {"mean": 0}}])

    def make_measured_pack(self, family):
        # Test-only conversion exercises the replay parser. It is deliberately
        # labeled an artificial test source, never shipped as real measurement.
        simulated = family.build_instance(0)
        public = simulated["public"]
        provenance = {"source_id": "unit-test-artificial-replay", "licence": "CC0-1.0", "source_url": "urn:unit-test:artificial-replay", "source_release": "fixture-v1", "source_checksum": simulated["provenance"]["source_checksum"]}
        observations = []
        for cid, values in simulated["private"]["outcomes"].items():
            for aid in values:
                observations.append({key: value for key, value in canonical_observation(simulated, cid, aid).items() if key in {"candidate_id", "assay_id", "value", "unit", "source_record_id"}})
        context = copy.deepcopy(public["context"])
        context["lab"] = simulated["lab"]
        return {"schema_version": "scitmax.pack.v1", "source_id": provenance["source_id"], "family_id": family.FAMILY_ID, "evidence_mode": "measured_replay", "provenance": provenance, "candidates": copy.deepcopy(public["candidates"]), "assays": copy.deepcopy(public["assays"]), "observations": observations, "initial_candidate_ids": list(dict.fromkeys(r["candidate_id"] for r in public["initial_observations"])), "context": context, "success": copy.deepcopy(public["success"])}

    def test_measured_replay_preserves_exact_values_and_source_records(self):
        for family in self.families:
            pack = self.make_measured_pack(family)
            spec, lab, submission, grade = self.run_reference(family, pack=pack)
            self.assertTrue(grade["passed"], grade)
            source = {(r["candidate_id"], r["assay_id"]): r for r in pack["observations"]}
            self.assertEqual(spec["evidence_mode"], "measured_replay")
            for record in lab.history()["observations"]:
                original = source[record["candidate_id"], record["assay_id"]]
                self.assertEqual(record["value"], original["value"])
                self.assertEqual(record["source_record_id"], original["source_record_id"])
                self.assertEqual(record["observation_kind"], "historical_measurement")

    def test_measured_seeds_change_visibility_not_stored_experiments(self):
        pack = self.make_measured_pack(enzyme)
        del pack["initial_candidate_ids"]
        pack["context"]["initial_count"] = 4
        a, b = enzyme.build_instance(0, pack), enzyme.build_instance(1, pack)
        self.assertNotEqual(a["public"]["initial_observations"], b["public"]["initial_observations"])
        self.assertEqual(a["private"]["outcomes"], b["private"]["outcomes"])
        self.assertEqual(a["public"]["success"], b["public"]["success"])

    def test_byte_pinned_starter_packs_and_separate_threshold_calibration(self):
        directory = Path(__file__).resolve().parents[2] / "science" / "packs"
        for family, name in ((enzyme, "ired"), (protein, "hydro"), (compound, "biogen_adme")):
            with self.subTest(pack=name):
                pack = json.loads((directory / (name + ".json")).read_text())
                self.assertEqual(len(pack["candidates"]), 512)
                self.assertFalse(pack["split"]["independent_benchmark_claim"])
                self.assertEqual(pack["context"]["initial_count"], 48)
                self.assertNotIn("initial_candidate_ids", pack)
                if name != "biogen_adme":
                    calibration = set(pack["context"]["threshold_calibration"]["record_ids"])
                    self.assertFalse(calibration & {r["source_record_id"] for r in pack["observations"]})
                    self.assertTrue(all(c["metadata"]["source_split"] == "train" and c["metadata"]["source_validation"] is False for c in pack["candidates"]))
                    if name == "hydro":
                        self.assertEqual({len(c["sequence"]) for c in pack["candidates"]}, {65})
                else:
                    calibration = set(pack["context"]["threshold_calibration"]["source_internal_ids"])
                    self.assertFalse(calibration & {c["metadata"]["source_internal_id"] for c in pack["candidates"]})
                    self.assertLess(len(pack["observations"]), 3 * len(pack["candidates"]))
                _, _, _, grade = self.run_reference(family, seed=2, pack=pack)
                self.assertTrue(grade["passed"], grade)

    def test_measured_pack_rejects_censoring_conflicts_units_and_insolvability(self):
        pack = self.make_measured_pack(enzyme)
        mutations = []
        bad = copy.deepcopy(pack)
        bad["observations"][0]["relation"] = ">"
        mutations.append(bad)
        bad = copy.deepcopy(pack)
        bad["observations"].append(copy.deepcopy(bad["observations"][0]))
        mutations.append(bad)
        bad = copy.deepcopy(pack)
        bad["observations"][0]["unit"] = "mM"
        mutations.append(bad)
        bad = copy.deepcopy(pack)
        bad["success"]["assay_bounds"]["specific_activity"]["lower"] = 1e9
        mutations.append(bad)
        bad = copy.deepcopy(pack)
        bad["context"]["lab"]["budget"] = 0.01
        mutations.append(bad)
        for bad in mutations:
            with self.assertRaises(ValueError):
                enzyme.build_instance(0, bad)

    def test_rank_and_feature_basis_are_identifiable_without_initial_solution(self):
        for family in self.families:
            spec = family.build_instance(4)
            public = spec["public"]
            vectors = {c["id"]: vector(c, public["context"]) for c in public["candidates"]}
            initial_ids = {r["candidate_id"] for r in public["initial_observations"]}
            self.assertLess(row_rank([vectors[cid] for cid in initial_ids]), len(next(iter(vectors.values()))))
            self.assertEqual(row_rank(list(vectors.values())), len(next(iter(vectors.values()))))

    def test_infrastructure_error_is_not_scientific_failure(self):
        spec, lab, submission, _ = self.run_reference(enzyme)
        ledger = lab.history()
        ledger["health"] = "infrastructure_error"
        with self.assertRaises(RuntimeError):
            enzyme.grade(spec, submission, ledger)


if __name__ == "__main__":
    unittest.main()
