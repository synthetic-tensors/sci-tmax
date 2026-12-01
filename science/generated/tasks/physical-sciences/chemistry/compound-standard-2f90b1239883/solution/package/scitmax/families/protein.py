"""Finite protein property targeting; interval success is distinct from maximization."""

from __future__ import annotations

import itertools
import random

from .molecular_helpers import (
    finish_instance, grade_campaign, measured_instance, opaque_id,
    reference_campaign, simulation_provenance,
)

FAMILY_ID = "protein_property_campaign"
DOMAIN = "life-sciences"
FIELD = "biology"
TITLE = "Design a diverse protein panel in a specified property interval"


def _build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard", _attempt: int = 0) -> dict:
    difficulty = {"foundation": "easy", "challenge": "hard"}.get(difficulty, difficulty)
    if difficulty not in {"easy", "standard", "hard"}:
        raise ValueError("difficulty must be foundation/easy, standard, or challenge/hard")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if pack is not None:
        return measured_instance(FAMILY_ID, DOMAIN, FIELD, TITLE, seed, pack, difficulty, minimum_assays=1, maximum_assays=1, interval=True)
    settings = {
        "easy": (4, 2, 3, 9, 60.0, 67.0),
        "standard": (6, 3, 4, 15, 62.0, 66.0),
        "hard": (8, 4, 4, 23, 62.0, 65.0),
    }
    sites, count, initial_count, budget, lower, upper = settings[difficulty]
    rng = random.Random(f"{FAMILY_ID}:{seed}:{_attempt}")
    names = [f"substitution_{i + 1}" for i in range(sites)]
    interactions = [[names[i], names[i + 1]] for i in range(0, sites, 2)]
    genotypes = list(itertools.product((0, 1), repeat=sites))
    rng.shuffle(genotypes)
    genotypes = genotypes[:128]
    candidates = [{
        "id": opaque_id(FAMILY_ID, seed, i), "features": dict(zip(names, genotype)),
        "metadata": {"candidate_kind": "synthetic protein genotype", "mutation_count": sum(genotype)},
    } for i, genotype in enumerate(genotypes)]
    main = [rng.choice((-1, 1)) * rng.uniform(1.4, 3.2) for _ in names]
    pairwise = [rng.choice((-1, 1)) * rng.uniform(0.8, 1.8) for _ in interactions]
    outcomes = {}
    for candidate in candidates:
        x = [2 * candidate["features"][name] - 1 for name in names]
        value = 60.0 + sum(a * b for a, b in zip(main, x)) + sum(c * x[2 * i] * x[2 * i + 1] for i, c in enumerate(pairwise))
        value = round(value + rng.uniform(-0.08, 0.08), 6)
        outcomes[candidate["id"]] = {"melting_temperature": {"value": value, "unit": "degC", "source_record_id": f"sim-protein-{candidate['id']}-tm"}}
    public = {
        "title": TITLE,
        "objective": "Acquire evidence for a diverse panel of variants within both bounds of the specified melting-temperature window.",
        "instructions": [
            "The endpoint is a desired interval: a variant above the upper bound fails even if it is more thermally stable.",
            "This fixture is a schematic, simulated protein genotype landscape. It provides no validated protein sequence, folding model, or laboratory stability prediction.",
            "Use the initial observations to model additive and pairwise changes, then update the model after informative assays and confirm each final interval match.",
            "Predictions must be submitted before observing the outcome. Cite each final measured value, unit and returned source_record_id.",
            "Melting temperature is interpreted only within the one stated assay context. A stored point record does not establish replicate uncertainty or physiological stability.",
        ],
        "candidates": candidates,
        "assays": [{"id": "melting_temperature", "unit": "degC", "description": "Stored simulated apparent melting temperature under one buffer and ramp condition; not a thermodynamic free energy.", "cost": 1.0, "prior_mean": 60.0, "prior_scale": 4.0, "noise_scale": 0.08}],
        "context": {
            "difficulty": difficulty, "feature_names": names,
            "feature_scaling": {name: {"center": 0.5, "scale": 0.5} for name in names},
            "interactions": interactions, "model_class": "unknown additive and specified pairwise genotype effects with fixed measurement perturbations",
            "assay_context": {"buffer": "fixed abstract reference buffer", "pH": 7.0, "thermal_ramp_degC_per_min": 1.0},
            "design_rationale": "An interval-targeting task can represent a process window; the benchmark does not assert that this interval is universally desirable for proteins.",
        },
        "success": {"required_count": count, "assay_bounds": {"melting_temperature": {"lower": lower, "upper": upper}}, "min_pairwise_distance": 2.0, "distance_metric": "hamming", "min_new_recommendations": count},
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
    for attempt in range(64):
        try:
            return _build_instance(seed, None, difficulty, attempt)
        except ValueError as exc:
            if not str(exc).startswith("Source pack has no evidence-supported diverse solution"):
                raise
    raise ValueError("Could not generate a feasible protein campaign within 64 deterministic attempts.")


def reference(public: dict, lab) -> dict:
    return reference_campaign(public, lab)


def grade(spec: dict, submission: dict, ledger: dict) -> dict:
    return grade_campaign(spec, submission, ledger)
