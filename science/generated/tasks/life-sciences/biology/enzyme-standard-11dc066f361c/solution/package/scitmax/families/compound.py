"""Budgeted in-vitro endpoint allocation, with explicit units and missing pairs."""

from __future__ import annotations

import random

from .molecular_helpers import (
    finish_instance, grade_campaign, measured_instance, opaque_id,
    reference_campaign, simulation_provenance,
)

FAMILY_ID = "compound_assay_allocation"
DOMAIN = "physical-sciences"
FIELD = "chemistry"
TITLE = "Allocate assays to find a diverse, fully supported compound panel"


def _build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard", _attempt: int = 0) -> dict:
    difficulty = {"foundation": "easy", "challenge": "hard"}.get(difficulty, difficulty)
    if difficulty not in {"easy", "standard", "hard"}:
        raise ValueError("difficulty must be foundation/easy, standard, or challenge/hard")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if pack is not None:
        return measured_instance(FAMILY_ID, DOMAIN, FIELD, TITLE, seed, pack, difficulty, minimum_assays=2, maximum_assays=4)
    settings = {"easy": (32, 2, 3, 32.0, 0.10), "standard": (56, 3, 3, 46.0, 0.15), "hard": (88, 4, 2, 60.0, 0.22)}
    pool_size, count, initial_count, budget, missing_rate = settings[difficulty]
    rng = random.Random(f"{FAMILY_ID}:{seed}:{_attempt}")
    names = ["logp", "tpsa_angstrom2", "molecular_weight_da", "fraction_csp3"]
    scaling = {
        "logp": {"center": 2.5, "scale": 1.5}, "tpsa_angstrom2": {"center": 80.0, "scale": 40.0},
        "molecular_weight_da": {"center": 375.0, "scale": 125.0}, "fraction_csp3": {"center": 0.5, "scale": 0.4},
    }
    interactions = [["logp", "tpsa_angstrom2"], ["molecular_weight_da", "fraction_csp3"]]
    assays = [
        {"id": "biochemical_pIC50", "unit": "-log10(mol/L)", "description": "Biochemical concentration-response potency transformed as -log10(IC50 in mol/L), in one fixed in-vitro assay. It is not clinical efficacy.", "cost": 1.0, "prior_mean": 6.4, "prior_scale": 1.0, "noise_scale": 0.02},
        {"id": "aqueous_solubility", "unit": "log10(mol/L)", "description": "Log10 aqueous solubility in mol/L at one fixed pH; higher values indicate greater solubility.", "cost": 1.5, "prior_mean": -3.5, "prior_scale": 1.0, "noise_scale": 0.025},
        {"id": "microsomal_clearance", "unit": "uL/min/mg", "description": "In-vitro intrinsic microsomal clearance normalized by microsomal protein. Lower values are preferred in this campaign, without inferring in-vivo exposure.", "cost": 2.5, "prior_mean": 25.0, "prior_scale": 10.0, "noise_scale": 0.3},
    ]
    # Descriptor-level surrogate physics is only a toy test world. Signs and
    # interactions vary between campaigns, preventing a fixed feature ranking.
    coefficients = {
        "biochemical_pIC50": [0.55 + rng.uniform(-0.35, 0.35), rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(-0.25, 0.25), rng.uniform(-0.2, 0.2)],
        "aqueous_solubility": [-0.65 + rng.uniform(-0.2, 0.2), 0.5 + rng.uniform(-0.2, 0.2), -0.15 + rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1)],
        "microsomal_clearance": [6.0 + rng.uniform(-3.0, 3.0), -4.0 + rng.uniform(-2.0, 2.0), 4.0 + rng.uniform(-2.0, 2.0), -2.0 + rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)],
    }
    candidates, outcomes = [], {}
    for i in range(pool_size):
        x = [rng.uniform(-1.0, 1.0) for _ in names]
        features = {name: round(scaling[name]["center"] + scaling[name]["scale"] * v, 8) for name, v in zip(names, x)}
        cid = opaque_id(FAMILY_ID, seed, i)
        candidates.append({"id": cid, "features": features, "metadata": {"candidate_kind": "synthetic descriptor-only pseudo-compound; no chemical structure asserted"}})
        # Use the rounded public features exactly to avoid hidden feature drift.
        x = [(features[n] - scaling[n]["center"]) / scaling[n]["scale"] for n in names]
        basis = x + [x[0] * x[1], x[2] * x[3]]
        outcomes[cid] = {}
        for assay in assays:
            value = assay["prior_mean"] + sum(a * b for a, b in zip(coefficients[assay["id"]], basis)) + rng.uniform(-assay["noise_scale"], assay["noise_scale"])
            if i < initial_count or rng.random() >= missing_rate:
                outcomes[cid][assay["id"]] = {"value": round(value, 7), "unit": assay["unit"], "source_record_id": f"sim-compound-{cid}-{assay['id']}"}
    public = {
        "title": TITLE,
        "objective": "Allocate unequal assay costs to complete a diverse panel satisfying potency, solubility and clearance constraints, while respecting unavailable endpoint pairs.",
        "instructions": [
            "This fixture contains synthetic descriptor-only pseudo-compounds and simulated endpoints. It is an experimental-design test world, not a chemistry synthesis or drug efficacy predictor.",
            "Inspect available_assays before requesting an experiment. An absent pair is unavailable, not a negative result or an untested value that this finite world can invent.",
            "Calibrate separate endpoint models on initial data, update them after acquisitions, and use cheap informative screens to decide where more expensive confirmations are worthwhile.",
            "A final recommendation needs acquired support for every endpoint. A high biochemical pIC50 cannot compensate for a failed solubility or clearance constraint.",
            "pIC50 is -log10(IC50 in mol/L); solubility is log10(mol/L); clearance is uL/min/mg. Preserve endpoint direction, unit and assay identity.",
            "Do not combine missing records with predicted values to claim a completed assay panel. Repeat acquisition reveals the identical stored record and no new replicate.",
        ],
        "candidates": candidates, "assays": assays,
        "context": {
            "difficulty": difficulty, "feature_names": names, "feature_scaling": scaling, "interactions": interactions,
            "model_class": "separate unknown descriptor-linear models with specified interactions and small fixed observation perturbations",
            "assay_context": {"biochemical_pIC50": "one abstract benign purified-target assay; fixed substrate/cofactor context", "aqueous_solubility": "fixed pH 7.4 and temperature 25 degC", "microsomal_clearance": "fixed abstract microsomal preparation and incubation context"},
            "missingness": "Availability is a source-like finite recording mask generated independently of assay values, except that calibration candidates have complete panels. No imputation is a measurement.",
            "uncertainty_scope": "Model uncertainty guides allocation; no repeat-measurement standard error, animal efficacy, human exposure, or safety conclusion is verified.",
        },
        "success": {
            "required_count": count,
            "assay_bounds": {"biochemical_pIC50": {"lower": 6.4}, "aqueous_solubility": {"lower": -4.0}, "microsomal_clearance": {"upper": 30.0}},
            "feature_bounds": {"molecular_weight_da": {"upper": 475.0}},
            "min_pairwise_distance": 0.65, "distance_metric": "normalized_euclidean", "min_new_recommendations": count,
        },
    }
    spec = {
        "schema_version": "scitmax.instance.v1", "family_id": FAMILY_ID, "family_version": "1.0.0", "seed": seed,
        "domain": DOMAIN, "field": FIELD, "evidence_mode": "simulation", "public": public,
        "private": {"outcomes": outcomes}, "provenance": simulation_provenance(FAMILY_ID, seed, outcomes),
    }
    return finish_instance(spec, [c["id"] for c in candidates[:initial_count]], {"budget": budget, "max_rounds": 48, "max_batch_size": 4, "max_requests": 256})


def build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard") -> dict:
    if pack is not None:
        return _build_instance(seed, pack, difficulty)
    for attempt in range(64):
        try:
            return _build_instance(seed, None, difficulty, attempt)
        except ValueError as exc:
            if not str(exc).startswith("Source pack has no evidence-supported diverse solution"):
                raise
    raise ValueError("Could not generate a feasible compound campaign within 64 deterministic attempts.")


def reference(public: dict, lab) -> dict:
    return reference_campaign(public, lab)


def grade(spec: dict, submission: dict, ledger: dict) -> dict:
    return grade_campaign(spec, submission, ledger)
