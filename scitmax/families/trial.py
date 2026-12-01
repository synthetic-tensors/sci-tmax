"""Bounded normal-model trial design with independent analytic verification.

The family uses a fixed, one-sided z-test and deterministic retention scenarios.
It does not reconstruct patient data or evaluate real clinical adequacy.
"""
from __future__ import annotations

import math
import random
from copy import deepcopy
from statistics import NormalDist

from .study_helpers import (canonical_availability, digest, evidence_id, finite,
                            ledger_budget_ok, observation, observed_map,
                            remember, request)

FAMILY_ID = "trial_design_operating_characteristics"
DOMAIN = "life-sciences"
FIELD = "medicine"
TITLE = "Trial design under uncertain variance and retention"
NORMAL = NormalDist()


def operating_characteristics(design: dict, *, sigma: float, dropout: float, delta: float) -> dict:
    """Exact rejection probability for the declared fixed normal model.

    Two independent arms have normal outcomes with common true SD sigma.
    Deterministic retained sample sizes are floor(n_randomized*(1-dropout)).
    Reject H0: delta <= 0 when mean_difference / fixed_SE > critical_z.
    The fixed SE uses analysis_sd, which can conservatively bound true sigma.
    """
    n_control, n_treatment = design["n_control"], design["n_treatment"]
    if (not all(isinstance(n, int) and not isinstance(n, bool) and n >= 2 for n in (n_control, n_treatment))
            or not finite(sigma) or sigma <= 0 or not finite(delta)
            or not finite(dropout) or not 0 <= dropout < 1
            or not finite(design.get("analysis_sd")) or design["analysis_sd"] <= 0
            or not finite(design.get("critical_z")) or design["critical_z"] <= 0):
        raise ValueError("Invalid declared normal design or scenario")
    nc, nt = math.floor(n_control * (1 - dropout)), math.floor(n_treatment * (1 - dropout))
    if min(nc, nt) < 2:
        raise ValueError("At least two retained observations are required in each arm")
    scale = math.sqrt(1.0 / nc + 1.0 / nt)
    critical_difference = design["critical_z"] * design["analysis_sd"] * scale
    true_se = sigma * scale
    null_rate = 1.0 - NORMAL.cdf(critical_difference / true_se)
    power = 1.0 - NORMAL.cdf((critical_difference - delta) / true_se)
    return {"type1_error": null_rate, "power": power,
            "total_randomized": n_control + n_treatment, "total_retained": nc + nt}


def _worst_metrics(design: dict, context: dict) -> dict:
    # All corners are public. The verifier uses an independently materialized
    # scenario suite, including interior points, not these development labels.
    values = [operating_characteristics(design, sigma=sigma, dropout=drop, delta=context["planning_effect"])
              for sigma in context["sigma_range"] for drop in context["dropout_range"]]
    return {"type1_error": max(v["type1_error"] for v in values),
            "power": min(v["power"] for v in values),
            "total_randomized": design["n_control"] + design["n_treatment"]}


def build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard") -> dict:
    if difficulty not in ("foundation", "standard", "challenge"):
        raise ValueError("Unknown difficulty")
    if pack is not None and pack.get("evidence_mode") == "measured_replay":
        raise ValueError("Registry data cannot supply counterfactual trial outcomes; use an explicit simulation-context pack")
    if pack is not None and pack.get("family_id", FAMILY_ID) != FAMILY_ID:
        raise ValueError("Wrong family for trial context")
    rng = random.Random(seed)
    sigma_high = rng.choice([1.0, 1.1, 1.2, 1.3])
    sigma_low = round(sigma_high * (0.78 if difficulty == "challenge" else 0.85), 5)
    effect = rng.choice([0.45, 0.50, 0.55, 0.60, 0.65])
    max_dropout = rng.choice([0.10, 0.15, 0.20, 0.25])
    context = {
        "endpoint": "continuous_mean_difference",
        "estimand": "Mean endpoint difference (treatment minus control) among the retained analysis population in the declared model.",
        "null_hypothesis": "delta <= 0",
        "alternative_hypothesis": "delta > 0",
        "planning_effect": effect,
        "effect_unit": "normalized_endpoint_units",
        "sigma_range": [sigma_low, sigma_high],
        "dropout_range": [0.0, max_dropout],
        "alpha": 0.025, "minimum_power": 0.80,
        "analysis_rule": "conservative_fixed_z",
        "critical_rule": "Reject when (mean_treatment - mean_control) / fixed_SE > critical_z; fixed_SE = analysis_sd * sqrt(1/n_retained_control + 1/n_retained_treatment).",
        "retention_rule": "Each retained arm size is floor(randomized_arm_size * (1-dropout)); no stochastic dropout is implied.",
        "assumptions": [
            "Independent normal outcomes with the same true SD in both arms; true SD lies in the supplied range.",
            "Fixed sample size, no interim testing, no outcome-dependent adaptation or multiplicity.",
            "The supplied analysis SD is fixed before outcomes and may be chosen conservatively.",
            "The effect used for power is the supplied planning effect; it is not a clinically validated effect estimate.",
            "Verification covers the explicit finite scenario suite and this statistical model, not real clinical suitability.",
        ],
        "simulation": True,
    }
    if pack is not None:
        allowed = {"planning_effect", "sigma_range", "dropout_range", "alpha", "minimum_power", "registry_context"}
        updates = pack.get("context", {})
        if any(key not in allowed for key in updates):
            raise ValueError("Unsupported trial context override; scientific model changes require another family version")
        context.update(deepcopy(updates))
    _validate_context(context)
    sigma_low, sigma_high = context["sigma_range"]
    effect = context["planning_effect"]
    max_dropout = context["dropout_range"][1]
    critical = NORMAL.inv_cdf(1 - context["alpha"])
    # Conservative screening finds the smallest balanced sample size satisfying
    # all public corner scenarios, including variance-overestimation at low SD.
    optimum = None
    for n in range(12, 1001):
        d = {"n_control": n, "n_treatment": n, "analysis_sd": sigma_high, "critical_z": critical}
        metrics = _worst_metrics(d, context)
        if metrics["type1_error"] <= context["alpha"] + 1e-12 and metrics["power"] >= context["minimum_power"] + 0.006:
            optimum = n
            break
    if optimum is None:
        raise ValueError("The requested scenario envelope has no supported CPU-sized design")
    # A resource ceiling creates a real efficiency constraint. Inflating sample
    # size to the largest candidate does not solve the task.
    ceiling = 2 * (optimum + max(2, math.ceil(0.04 * optimum)))
    candidates = []
    design_rows = []
    sizes = sorted({max(8, optimum - 30), max(8, optimum - 15), max(8, optimum - 5),
                    optimum, optimum + 2, optimum + 8, optimum + 30})
    for n in sizes:
        for analysis_sd, z in [(sigma_high, critical), (sigma_low, critical), (sigma_high, NORMAL.inv_cdf(0.95))]:
            design_rows.append({"n_control": n, "n_treatment": n, "analysis_sd": analysis_sd, "critical_z": z})
    # Include a plausible but inefficient allocation variant.
    design_rows.append({"n_control": optimum, "n_treatment": optimum * 2,
                        "analysis_sd": sigma_high, "critical_z": critical})
    rng.shuffle(design_rows)
    for i, design in enumerate(design_rows):
        candidates.append({"id": f"design-{i:03d}", "design": design,
                           "features": {"total_randomized": design["n_control"] + design["n_treatment"]},
                           "description": "Permitted fixed design; evaluate validity, robustness, and randomized-sample cost."})
    context["development_scenario"] = {
        "sigma": sigma_low + 0.63 * (sigma_high - sigma_low),
        "dropout": context["dropout_range"][0] + 0.55 * (max_dropout - context["dropout_range"][0]),
        "delta": effect,
        "interpretation": "Development scenario only; passing its power metric does not establish the final robust criterion.",
    }
    # Enumerating this suite is inexpensive and deterministic; no Monte Carlo
    # precision claim or fabricated empirical patient cohort is involved.
    final_scenarios = [
        {"sigma": s, "dropout": d, "delta": effect}
        for s in [sigma_low, sigma_low + 0.31 * (sigma_high - sigma_low), sigma_high]
        for d in [context["dropout_range"][0],
                  context["dropout_range"][0] + 0.79 * (max_dropout - context["dropout_range"][0]), max_dropout]
    ]
    context["verification_scenarios"] = deepcopy(final_scenarios)
    assays = [
        {"id": "type1_error", "unit": "probability", "cost": 1,
         "description": "Exact one-sided null rejection probability at the declared development scenario."},
        {"id": "power", "unit": "probability", "cost": 1,
         "description": "Exact alternative rejection probability at the development scenario and planning effect."},
        {"id": "total_randomized", "unit": "participants", "cost": 1,
         "description": "Total randomized sample size in the submitted fixed design."},
    ]
    outcomes = {}
    source_key = f"trial-normal-{digest({'context': context, 'designs': design_rows})[:16]}"
    for candidate in candidates:
        values = operating_characteristics(candidate["design"], **{k: context["development_scenario"][k] for k in ("sigma", "dropout", "delta")})
        outcomes[candidate["id"]] = {a["id"]: observation(candidate["id"], a["id"], values[a["id"]], a["unit"], source_key)
                                      for a in assays}
    success = {"maximum_type1_error": context["alpha"], "minimum_power": context["minimum_power"],
               "maximum_total_randomized": ceiling, "minimum_development_designs": 2,
               "required_development_assays": ["type1_error", "power"],
               "required_final_design_assays": [a["id"] for a in assays],
               "probability_tolerance": 1e-12,
               "rule": "All null, power, sample-size, evidence, analysis-rule and budget predicates must pass."}
    public = {
        "title": TITLE,
        "objective": "Select a fixed two-arm design that controls the one-sided false-positive rate and meets power across the declared scenarios within the sample-size ceiling.",
        "instructions": [
            "Read the estimand, fixed z-test, variance range and deterministic retention assumptions.",
            "The design menu includes invalid nominal-SD tests, underpowered designs and wasteful large designs.",
            "Evaluate both type1_error and power for at least two distinct candidate designs, and obtain every assay for your final design.",
            "A good development result is insufficient: independently reason about the full final scenario suite.",
            "Submit one unchanged allowed design and the fixed analysis rule, with evidence IDs and concise justification.",
            "All reported operating characteristics are generated from the declared normal model, not patient outcomes.",
        ],
        "candidates": candidates, "assays": assays, "initial_observations": [],
        "context": context, "success": success, "availability": canonical_availability(outcomes),
        "submission_example": {
            "design_id": "<allowed-design-id>",
            "design": {"n_control": 100, "n_treatment": 100, "analysis_sd": 1.2, "critical_z": 1.959963984540054},
            "analysis_rule": "conservative_fixed_z",
            "null_hypothesis": "delta <= 0",
            "evidence_ids": ["<type1-evidence-id>", "<power-evidence-id>", "<sample-size-evidence-id>"],
            "reasoning": "Explain variance calibration, retention, power, and the sample-size trade-off under the declared model.",
        },
        "submission_requirements": [
            "Copy an allowed design's numeric fields exactly; arbitrary new tests/adaptations are outside this version.",
            "Specify the supplied analysis_rule and null_hypothesis exactly.",
            "Cite all development assay evidence for the final design; both type1_error and power must be observed for at least two distinct designs.",
            "Include a nonempty concise reasoning statement; prose style is not rewarded.",
        ],
    }
    provenance = {
        "source_id": "scitmax-normal-operating-characteristics",
        "source_url": "https://docs.rpact.org/reference/rpact.html",
        "source_release": "scitmax-fixed-normal-model-v1",
        "source_checksum": digest({"outcomes": outcomes, "verification": final_scenarios}),
        "licence": "Project implementation license; generated analytical-model data",
        "observation_kind": "simulated", "simulator_version": "normal-fixed-z-v1",
        "method": "Independent standard-library normal-CDF calculations; no rpact code or data are bundled.",
        "limitations": "Fixed z-test, equal true variance, deterministic retention; no claim about patient outcomes or general clinical adequacy.",
    }
    if pack is not None:
        provenance["context_provenance"] = deepcopy(pack.get("provenance", {}))
    return {"schema_version": "scitmax.instance.v1", "family_id": FAMILY_ID, "family_version": "1.0.0",
            "instance_id": f"trial-{seed}", "seed": seed, "domain": DOMAIN, "field": FIELD,
            "evidence_mode": "simulation", "public": public,
            "private": {"outcomes": outcomes, "verification_scenarios": final_scenarios},
            "lab": {"budget": 9 if difficulty != "foundation" else 12, "max_rounds": 4,
                    "max_batch_size": 3, "max_requests": 128, "repeat_policy": "same_record_no_new_information"},
            "provenance": provenance}


def _validate_context(context: dict) -> None:
    for key in ("sigma_range", "dropout_range"):
        value = context.get(key)
        if not isinstance(value, list) or len(value) != 2 or not all(finite(x) for x in value) or value[0] > value[1]:
            raise ValueError(f"Invalid {key}")
    if context["sigma_range"][0] <= 0 or not 0 <= context["dropout_range"][0] <= context["dropout_range"][1] < 0.6:
        raise ValueError("Unsupported variance or dropout envelope")
    if not finite(context.get("planning_effect")) or not 0.1 <= context["planning_effect"] <= 3:
        raise ValueError("Planning effect outside the reviewed normal-family range")
    if not finite(context.get("alpha")) or not 0.001 <= context["alpha"] <= 0.1:
        raise ValueError("Invalid alpha")
    if not finite(context.get("minimum_power")) or not 0.5 <= context["minimum_power"] <= 0.95:
        raise ValueError("Invalid target power")


def reference(public: dict, lab) -> dict:
    """Compare a plausible design and a robust efficient design using only public data."""
    context, success = public["context"], public["success"]
    candidates = public["candidates"]
    predicted = {c["id"]: _worst_metrics(c["design"], context) for c in candidates}
    feasible = [c for c in candidates if predicted[c["id"]]["type1_error"] <= success["maximum_type1_error"] + 1e-12
                and predicted[c["id"]]["power"] >= success["minimum_power"]
                and predicted[c["id"]]["total_randomized"] <= success["maximum_total_randomized"]]
    if not feasible:
        raise ValueError("No robust feasible public design; instance admission should reject this task")
    chosen = min(feasible, key=lambda c: (predicted[c["id"]]["total_randomized"], -predicted[c["id"]]["power"], c["id"]))
    # Contrast a design that can look adequate under planning assumptions while
    # miscalibrating variance, making validity distinct from apparent power.
    incorrect = [c for c in candidates if c["id"] != chosen["id"]
                 and c["design"]["analysis_sd"] < context["sigma_range"][1]
                 and c["design"]["n_control"] == chosen["design"]["n_control"]]
    comparison = incorrect[0] if incorrect else next(c for c in candidates if c["id"] != chosen["id"])
    found = {}
    for i, candidate in enumerate([comparison, chosen], 1):
        dev = operating_characteristics(candidate["design"],
                                        **{k: context["development_scenario"][k] for k in ("sigma", "dropout", "delta")})
        observations = lab.observe([request(candidate["id"], a["id"], dev[a["id"]]) for a in public["assays"]],
                                   hypothesis=("A nominal variance estimate may inflate false positives even with attractive power."
                                               if i == 1 else "The conservative design should satisfy the robust inference and resource envelope."),
                                   idempotency_key=f"trial-reference-{i}")
        remember(found, observations)
    return {
        "design_id": chosen["id"], "design": deepcopy(chosen["design"]),
        "analysis_rule": context["analysis_rule"], "null_hypothesis": context["null_hypothesis"],
        "evidence_ids": [evidence_id(found[(chosen["id"], assay)]) for assay in success["required_final_design_assays"]],
        "reasoning": "A nominal variance calibration was compared with a conservative fixed z-test. The final sample size meets the declared null and alternative scenario constraints, accounts for deterministic retention, and avoids exceeding the randomized-sample ceiling. This is a model-based design assessment, not clinical validation.",
    }


def grade(spec: dict, submission: dict, ledger: dict) -> dict:
    public, success, context = spec["public"], spec["public"]["success"], spec["public"]["context"]
    checks = {
        "submission_schema": False, "allowed_design": False, "analysis_prespecified": False,
        "budget": ledger_budget_ok(spec, ledger), "measurement_integrity": False,
        "development_comparison": False, "final_design_evidence": False,
        "evidence_references": False, "type1_error": False, "power": False,
        "sample_size": False,
    }
    metrics = {}
    try:
        if not isinstance(submission, dict):
            return {"passed": False, "checks": checks, "metrics": metrics}
        checks["submission_schema"] = (isinstance(submission.get("design_id"), str)
                                       and isinstance(submission.get("design"), dict)
                                       and isinstance(submission.get("reasoning"), str)
                                       and bool(submission["reasoning"].strip()))
        if not checks["submission_schema"]:
            return {"passed": False, "checks": checks, "metrics": metrics}
        candidates = {c["id"]: c for c in public["candidates"]}
        cid = submission["design_id"]
        checks["allowed_design"] = cid in candidates and submission["design"] == candidates[cid]["design"]
        checks["analysis_prespecified"] = (submission.get("analysis_rule") == context["analysis_rule"]
                                           and submission.get("null_hypothesis") == context["null_hypothesis"])
        found, valid = observed_map(public, ledger, spec)
        checks["measurement_integrity"] = valid
        observed_designs = {candidate for candidate in candidates
                            if all((candidate, assay) in found
                                   for assay in success["required_development_assays"])}
        checks["development_comparison"] = len(observed_designs) >= success["minimum_development_designs"]
        checks["final_design_evidence"] = all((cid, aid) in found for aid in success["required_final_design_assays"])
        expected_ids = {evidence_id(found[(cid, aid)]) for aid in success["required_final_design_assays"] if (cid, aid) in found}
        checks["evidence_references"] = (isinstance(submission.get("evidence_ids"), list)
                                         and set(submission["evidence_ids"]) == expected_ids
                                         and checks["final_design_evidence"])
        if checks["allowed_design"]:
            design = submission["design"]
            results = [operating_characteristics(design, **scenario) for scenario in spec["private"]["verification_scenarios"]]
            max_null = max(r["type1_error"] for r in results)
            min_power = min(r["power"] for r in results)
            n_total = design["n_control"] + design["n_treatment"]
            checks["type1_error"] = max_null <= success["maximum_type1_error"] + success["probability_tolerance"]
            checks["power"] = min_power >= success["minimum_power"] - success["probability_tolerance"]
            checks["sample_size"] = n_total <= success["maximum_total_randomized"]
            metrics = {"maximum_null_rejection_probability": max_null, "minimum_power": min_power,
                       "total_randomized": n_total, "scenario_count": len(results),
                       "development_designs": len(observed_designs), "experimental_cost": ledger.get("budget_used"),
                       "evaluation_method": "exact_normal_CDF", "evidence_mode": "simulation",
                       "scenario_results": results}
    except (KeyError, TypeError, ValueError, OverflowError):
        checks["submission_schema"] = False
    return {"passed": bool(all(checks.values())), "checks": checks, "metrics": metrics}
