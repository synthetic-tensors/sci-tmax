"""Finite enzyme activity campaigns with measured replay or a labeled toy landscape."""

from __future__ import annotations

import itertools
import random

from .molecular_helpers import (
    finish_instance, grade_campaign, measured_instance, opaque_id,
    reference_campaign, simulation_provenance,
)

FAMILY_ID = "enzyme_activity_campaign"
DOMAIN = "life-sciences"
FIELD = "biology"
TITLE = "Identify diverse active enzyme variants with a finite assay budget"


def _build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard", _attempt: int = 0) -> dict:
    difficulty = {"foundation": "easy", "challenge": "hard"}.get(difficulty, difficulty)
    if difficulty not in {"easy", "standard", "hard"}:
        raise ValueError("difficulty must be foundation/easy, standard, or challenge/hard")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if pack is not None:
        spec = measured_instance(FAMILY_ID, DOMAIN, FIELD, TITLE, seed, pack, difficulty, minimum_assays=1, maximum_assays=1)
        if any("lower" not in bound for bound in spec["public"]["success"]["assay_bounds"].values()):
            raise ValueError("An enzyme activity campaign requires a lower activity bound.")
        return spec
    settings = {
        "easy": (4, 2, 3, 9, 90.0),
        "standard": (6, 3, 4, 14, 100.0),
        "hard": (8, 4, 4, 20, 105.0),
    }
    sites, count, initial_count, budget, threshold = settings[difficulty]
    rng = random.Random(f"{FAMILY_ID}:{seed}:{_attempt}")
    names = [f"substitution_{i + 1}" for i in range(sites)]
    interactions = [[names[i], names[i + 1]] for i in range(0, sites, 2)]
    genotypes = list(itertools.product((0, 1), repeat=sites))
    rng.shuffle(genotypes)
    genotypes = genotypes[:128]
    candidates = [{
        "id": opaque_id(FAMILY_ID, seed, i),
        "features": dict(zip(names, genotype)),
        "metadata": {"candidate_kind": "synthetic enzyme genotype", "mutation_count": sum(genotype)},
    } for i, genotype in enumerate(genotypes)]
    # Epistatic coefficients have substantial magnitude: additive-only ranking
    # cannot represent the landscape, and feature names never encode the signs.
    main = [rng.choice((-1, 1)) * rng.uniform(5.0, 10.0) for _ in names]
    epistasis = [rng.choice((-1, 1)) * rng.uniform(9.0, 15.0) for _ in interactions]
    outcomes = {}
    for candidate in candidates:
        x = [2 * candidate["features"][name] - 1 for name in names]
        value = 80.0 + sum(a * b for a, b in zip(main, x)) + sum(coefficient * x[2 * i] * x[2 * i + 1] for i, coefficient in enumerate(epistasis))
        # A fixed stored assay perturbation, never resampled on repeat requests.
        value = round(max(0.1, value + rng.uniform(-0.25, 0.25)), 6)
        outcomes[candidate["id"]] = {"specific_activity": {"value": value, "unit": "U/mg", "source_record_id": f"sim-enzyme-{candidate['id']}-activity"}}
    public = {
        "title": TITLE,
        "objective": "Select a diverse panel whose acquired specific-activity records exceed the declared threshold, while learning a landscape with nonadditive substitution effects.",
        "instructions": [
            "This is an explicitly artificial six/eight/four-site enzyme activity landscape, not a validated sequence-to-activity predictor or a physical enzyme design claim.",
            "0/1 substitution indicators identify two states at each modeled site. Effects and pairwise epistasis are unknown. The supplied interaction basis is a modeling hypothesis, not fitted coefficients.",
            "Use initial observations to choose informative assays, update your uncertainty after each result, and then confirm the proposed diverse hit panel.",
            "Send a prediction.mean for each requested specific_activity assay. Its value is a pre-result forecast, not an asserted measurement.",
            "Activity is a stored simulated point measurement in U/mg under one fixed artificial assay context. Repeating it yields no independent replicate.",
        ],
        "candidates": candidates,
        "assays": [{"id": "specific_activity", "unit": "U/mg", "description": "Specific activity at the fixed simulated substrate, pH and temperature context; 1 U = 1 micromole converted per minute.", "cost": 1.0, "prior_mean": 80.0, "prior_scale": 15.0, "noise_scale": 0.25}],
        "context": {
            "difficulty": difficulty, "feature_names": names,
            "feature_scaling": {name: {"center": 0.5, "scale": 0.5} for name in names},
            "interactions": interactions, "model_class": "unknown additive effects plus specified pairwise epistasis and small fixed perturbations; simulated activity is floored at 0.1 U/mg to remain positive",
            "assay_context": {"substrate": "abstract benign substrate S", "temperature_degC": 30.0, "pH": 7.0},
            "uncertainty_scope": "Model uncertainty concerns unmeasured candidates. No experimental variance or replicate confidence interval can be inferred from a repeated stored record.",
        },
        "success": {"required_count": count, "assay_bounds": {"specific_activity": {"lower": threshold}}, "min_pairwise_distance": 2.0, "distance_metric": "hamming", "min_new_recommendations": count},
    }
    spec = {
        "schema_version": "scitmax.instance.v1", "family_id": FAMILY_ID, "family_version": "1.0.0", "seed": seed,
        "domain": DOMAIN, "field": FIELD, "evidence_mode": "simulation", "public": public,
        "private": {"outcomes": outcomes}, "provenance": simulation_provenance(FAMILY_ID, seed, outcomes),
    }
    return finish_instance(spec, [c["id"] for c in candidates[:initial_count]], {"budget": budget, "max_rounds": budget, "max_batch_size": 4})


def build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard") -> dict:
    if pack is not None:
        return _build_instance(seed, pack, difficulty)
    # Reject infeasible generated worlds before publication. This is a builder
    # feasibility check, never a hidden-label shortcut used by the learner.
    for attempt in range(64):
        try:
            return _build_instance(seed, None, difficulty, attempt)
        except ValueError as exc:
            if not str(exc).startswith("Source pack has no evidence-supported diverse solution"):
                raise
    raise ValueError("Could not generate a feasible enzyme campaign within 64 deterministic attempts.")


def reference(public: dict, lab) -> dict:
    return reference_campaign(public, lab)


def grade(spec: dict, submission: dict, ledger: dict) -> dict:
    return grade_campaign(spec, submission, ledger)
