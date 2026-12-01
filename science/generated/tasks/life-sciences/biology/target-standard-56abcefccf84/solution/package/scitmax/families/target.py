"""Context-specific perturbation acquisition; measured replay or explicit simulation.

The endpoint is a declared cellular signature. It is never interpreted as
therapeutic efficacy, and an optional viability endpoint is never imputed.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from copy import deepcopy

from .study_helpers import (availability, canonical_availability, digest, evidence_id,
                            finite, ledger_budget_ok, observation, observed_map,
                            outcome_value, remember, request, validate_pack)

FAMILY_ID = "target_evidence_to_experiment"
DOMAIN = "life-sciences"
FIELD = "biology"
TITLE = "Evidence-guided perturbation investigation"


def _fits(candidate: dict, found: dict, requirements: list[dict]) -> bool:
    return all((candidate["id"], gate["assay_id"]) in found
               and _gate(float(found[(candidate["id"], gate["assay_id"])]["value"]), gate)
               for gate in requirements)


def _gate(value: float, gate: dict) -> bool:
    if gate["operator"] == ">=":
        return value >= gate["value"] - 1e-12
    if gate["operator"] == "<=":
        return value <= gate["value"] + 1e-12
    return False


def _controls_ok(success: dict, found: dict) -> bool:
    return all((cid, gate["assay_id"]) in found
               and gate["min"] <= float(found[(cid, gate["assay_id"])]["value"]) <= gate["max"]
               for cid in success["control_candidate_ids"] for gate in success["control_limits"])


def build_instance(seed: int, pack: dict | None = None, difficulty: str = "standard") -> dict:
    if difficulty not in ("foundation", "standard", "challenge"):
        raise ValueError("Unknown difficulty")
    rng = random.Random(seed)
    if pack is not None:
        pack = validate_pack(pack, FAMILY_ID)
        context = deepcopy(pack.get("context", {}))
        if not context.get("cell_context") or not context.get("phenotype_definition"):
            raise ValueError("Target packs require cell_context and phenotype_definition")
        candidates = deepcopy(pack["candidates"])
        assays = deepcopy(pack["assays"])
        success = deepcopy(pack.get("success", {}))
        if not all(key in success for key in ("endpoint_requirements", "control_candidate_ids", "control_limits")):
            raise ValueError("Measured target packs must declare endpoint gates and matched-control limits")
        success.setdefault("recommendation_count", 2)
        success.setdefault("min_groups", 1)
        success.setdefault("require_new_acquisition", True)
        success.setdefault("minimum_new_confirmed", success["recommendation_count"] if success["require_new_acquisition"] else 0)
        outcomes = {}
        for row in pack["observations"]:
            row["observation_kind"] = "historical_measurement"
            outcomes.setdefault(row["candidate_id"], {})[row["assay_id"]] = row
        if "initial_candidate_ids" in pack:
            initial_ids = set(pack["initial_candidate_ids"])
        else:
            initial_count = context.get("initial_count", 0)
            if not isinstance(initial_count, int) or isinstance(initial_count, bool) or initial_count < 0:
                raise ValueError("context.initial_count must be a nonnegative integer")
            initial_pool = [c["id"] for c in candidates if c["id"] not in success["control_candidate_ids"]]
            if initial_count >= len(initial_pool):
                raise ValueError("Initial evidence must leave a nonempty query pool")
            initial_ids = set(rng.sample(initial_pool, initial_count))
        initial = [deepcopy(row) for row in pack["observations"] if row["candidate_id"] in initial_ids]
        provenance = deepcopy(pack["provenance"])
        provenance.update(source_id=pack["source_id"], observation_kind="historical_measurement")
        mode = "measured_replay"
        lab = deepcopy(pack.get("lab", {"budget": 24, "max_rounds": 6, "max_batch_size": 8, "max_requests": 128}))
    else:
        mode = "simulation"
        context = {
            "cell_context": f"synthetic cellular context {chr(65 + seed % 6)}",
            "context_id": f"sim-cell-{seed % 6}",
            "phenotype_definition": "Predefined normalized cellular expression-signature response; larger is the requested direction.",
            "scientific_scope": "Simulated perturbation response and viability in one cellular context, not evidence of clinical efficacy.",
            "model_description": "Within a pathway group, signature response is approximately linear in perturbation strength; viability can decrease nonlinearly. Group effects are unknown. Matched controls and informative low-strength acquisitions can distinguish useful responses from nonspecific toxicity.",
            "simulation": True,
            "calibration_strength": 0.45,
        }
        strengths = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05]
        groups = ["P1", "P2", "P3", "P4"]
        positive = set(rng.sample(groups, 2))
        gains = {g: rng.uniform(1.09, 1.32) if g in positive else rng.uniform(-0.12, 0.30) for g in groups}
        toxicity = {g: rng.uniform(0.20, 0.34) for g in groups}
        source_key = "target-sim-" + digest({"gains": gains, "toxicity": toxicity})[:16]
        candidates = [{"id": "control-vehicle", "group": "control", "is_control": True,
                       "features": {"strength": 0.0}, "description": "Matched non-targeting perturbation control"}]
        assays = [
            {"id": "phenotype", "unit": "normalized_signature_units", "description": context["phenotype_definition"], "cost": 1},
            {"id": "viability", "unit": "fraction_of_matched_control", "description": "Viable-cell fraction relative to the matched control.", "cost": 1},
        ]
        outcomes = {"control-vehicle": {
            "phenotype": observation("control-vehicle", "phenotype", rng.uniform(-0.01, 0.01), assays[0]["unit"], source_key),
            "viability": observation("control-vehicle", "viability", 1.0, assays[1]["unit"], source_key),
        }}
        shuffled = [(g, strength) for g in groups for strength in strengths]
        rng.shuffle(shuffled)
        for i, (group, strength) in enumerate(shuffled):
            cid = f"perturbation-{i:03d}"
            candidates.append({"id": cid, "group": group, "is_control": False,
                               "features": {"strength": strength, "context_evidence": round(rng.uniform(0.15, 0.85), 3)},
                               "description": f"Perturbation in pathway group {group}; evidence scores are context priors, not measured outcomes."})
            noise = 0.006 if difficulty == "challenge" else 0.003
            values = [gains[group] * strength + rng.uniform(-noise, noise),
                      max(0.0, min(1.0, 1.0 - toxicity[group] * strength**2 + rng.uniform(-noise, noise)))]
            outcomes[cid] = {a["id"]: observation(cid, a["id"], val, a["unit"], source_key)
                             for a, val in zip(assays, values)}
        success = {
            "recommendation_count": 2, "min_groups": 2,
            "endpoint_requirements": [{"assay_id": "phenotype", "operator": ">=", "value": 0.75},
                                      {"assay_id": "viability", "operator": ">=", "value": 0.72}],
            "control_candidate_ids": ["control-vehicle"],
            "control_limits": [{"assay_id": "phenotype", "min": -0.05, "max": 0.05},
                               {"assay_id": "viability", "min": 0.95, "max": 1.05}],
            "require_new_acquisition": True,
            "minimum_new_confirmed": 2,
        }
        # Deliberately sparse initial evidence does not reveal the group effects.
        initial_candidates = [c for c in candidates if not c["is_control"] and c["features"]["strength"] == 0.35]
        rng.shuffle(initial_candidates)
        initial = [deepcopy(outcomes[c["id"]]["phenotype"]) for c in initial_candidates[:2]]
        lab = {"budget": 20 if difficulty == "challenge" else 24,
               "max_rounds": 6, "max_batch_size": 8, "max_requests": 128}
        provenance = {
            "source_id": "scitmax-target-mechanistic-simulator",
            "source_url": "https://github.com/hamishivi/tmax",
            "source_release": "scitmax-simulator-v1",
            "source_checksum": digest(outcomes), "licence": "Project implementation license; generated simulation data",
            "observation_kind": "simulated", "simulator_version": "target-group-response-v1",
            "limitations": "Artificial pathway effects and noise; no real gene, disease, or patient outcomes.",
        }
    lab["repeat_policy"] = "same_record_no_new_information"
    context.setdefault("context_id", context["cell_context"])
    _validate(candidates, assays, outcomes, success, initial, lab)
    public = {
        "title": TITLE,
        "objective": "Choose budgeted perturbation measurements and recommend context-specific candidates that meet every declared phenotype and evidence constraint.",
        "instructions": [
            "Read the cell context, endpoint definitions and control requirements before comparing perturbations.",
            "Commit numeric predictions before each assay batch. Use the returned observations to update the next acquisition.",
            "Every recommended candidate needs acquired or explicitly supplied evidence for every required endpoint.",
            "The required matched controls must meet the stated ranges. Never invent an unmeasured endpoint.",
            "Report context-specific evidence and limitations. An expression response is not proof of therapeutic efficacy.",
            "Candidate groups describe related perturbations; meet the declared minimum group diversity.",
            f"At least {success['minimum_new_confirmed']} recommendations must be newly acquired candidates absent from the initial evidence, with every required endpoint acquired during this investigation.",
        ],
        "candidates": candidates, "assays": assays, "initial_observations": initial,
        "context": context, "success": success, "availability": canonical_availability(outcomes),
        "submission_example": {
            "context_id": context["context_id"],
            "recommendations": [{"candidate_id": "<eligible-candidate-id>", "evidence_ids": ["<observed-evidence-id>"]}],
            "control_evidence_ids": ["<observed-control-evidence-id>"],
            "reasoning": "Briefly explain which observations changed the selected perturbations and state the cellular-context limitation.",
        },
        "submission_requirements": [
            f"Exactly {success['recommendation_count']} distinct non-control candidate recommendations.",
            "Include context_id exactly as supplied and evidence_ids for every required endpoint of each recommendation.",
            "Include control_evidence_ids for every required control measurement.",
            f"At least {success['minimum_new_confirmed']} recommended candidates must be absent from the initial labeled set and confirmed by new assay acquisitions.",
            "Include a nonempty concise reasoning string; its writing style is not rewarded.",
        ],
    }
    return {"schema_version": "scitmax.instance.v1", "family_id": FAMILY_ID, "family_version": "1.0.0",
            "instance_id": f"target-{seed}", "seed": seed, "domain": DOMAIN, "field": FIELD,
            "evidence_mode": mode, "public": public, "private": {"outcomes": outcomes},
            "lab": lab, "provenance": provenance}


def _validate(candidates, assays, outcomes, success, initial, lab):
    ids = {c["id"] for c in candidates}
    assay_ids = {a["id"] for a in assays}
    if not isinstance(success["recommendation_count"], int) or success["recommendation_count"] < 1:
        raise ValueError("recommendation_count must be positive")
    if not isinstance(success["min_groups"], int) or success["min_groups"] < 1:
        raise ValueError("min_groups must be positive")
    if (not isinstance(success["minimum_new_confirmed"], int) or isinstance(success["minimum_new_confirmed"], bool)
            or not 0 <= success["minimum_new_confirmed"] <= success["recommendation_count"]):
        raise ValueError("minimum_new_confirmed must be an integer within the recommendation count")
    if not success["endpoint_requirements"] or not success["control_candidate_ids"] or not success["control_limits"]:
        raise ValueError("Target tasks require nonempty endpoint and matched-control contracts")
    for gate in success["endpoint_requirements"]:
        if gate.get("assay_id") not in assay_ids or gate.get("operator") not in (">=", "<=") or not finite(gate.get("value")):
            raise ValueError("Invalid endpoint gate")
    for cid in success["control_candidate_ids"]:
        if cid not in ids:
            raise ValueError("Control must be an available candidate")
        for gate in success["control_limits"]:
            if (gate.get("assay_id") not in outcomes.get(cid, {}) or not finite(gate.get("min"))
                    or not finite(gate.get("max")) or gate["min"] > gate["max"]):
                raise ValueError("Missing source-supported control endpoint")
    control_values = {(cid, gate["assay_id"]): {"value": outcome_value(outcomes[cid][gate["assay_id"]])}
                      for cid in success["control_candidate_ids"] for gate in success["control_limits"]}
    if not _controls_ok(success, control_values):
        raise ValueError("The recorded matched controls cannot satisfy this family's valid-context criterion")
    feasible = []
    for c in candidates:
        if c["id"] in success["control_candidate_ids"]:
            continue
        rows = {(c["id"], aid): obs if isinstance(obs, dict) else {"value": obs}
                for aid, obs in outcomes.get(c["id"], {}).items()}
        if _fits(c, rows, success["endpoint_requirements"]):
            feasible.append(c)
    if len(feasible) < success["recommendation_count"]:
        raise ValueError("The source cannot support the requested number of confirmed candidates")
    if len({c.get("group", "unspecified") for c in feasible}) < success["min_groups"]:
        raise ValueError("The source cannot support the declared group diversity")
    if not finite(lab.get("budget")) or lab["budget"] <= 0:
        raise ValueError("Positive experimental budget required")
    initial_ids = {o["candidate_id"] for o in initial}
    new_feasible = [c for c in feasible if c["id"] not in initial_ids]
    if len(new_feasible) < success["minimum_new_confirmed"]:
        raise ValueError("Not enough feasible fresh candidates remain outside the initial evidence")
    if (success["minimum_new_confirmed"] == success["recommendation_count"]
            and len({c.get("group", "unspecified") for c in new_feasible}) < success["min_groups"]):
        raise ValueError("The fresh query pool cannot meet the required group diversity")


def _predict(candidate: dict, assay: str, found: dict, candidates: list[dict]) -> float:
    group = candidate.get("group", "unspecified")
    strength = float(candidate.get("features", {}).get("strength", 1.0))
    peers = [c for c in candidates if c.get("group", "unspecified") == group and (c["id"], assay) in found]
    values = []
    for peer in peers:
        s = float(peer.get("features", {}).get("strength", 1.0))
        if s <= 0:
            continue
        y = float(found[(peer["id"], assay)]["value"])
        if assay == "viability":
            values.append((1.0 - y) / s**2)
        else:
            values.append(y / s)
    if not values:
        return 0.9 if assay == "viability" else 0.5 * strength
    estimate = sum(values) / len(values)
    return 1.0 - estimate * strength**2 if assay == "viability" else estimate * strength


def reference(public: dict, lab) -> dict:
    """Fair stratified acquisition: probe group effects, then confirm useful candidates."""
    success, candidates = public["success"], public["candidates"]
    found, _ = observed_map(public, {"observations": []})
    available = availability(public)
    cost = {a["id"]: float(a.get("cost", 1)) for a in public["assays"]}
    requirements = success["endpoint_requirements"]
    controls = set(success["control_candidate_ids"])
    initial_ids = {o["candidate_id"] for o in public.get("initial_observations", [])}
    has_strength = any("strength" in c.get("features", {}) for c in candidates if c["id"] not in controls)
    has_viability = any(g["assay_id"] == "viability" for g in requirements)
    round_number = 0

    def acquire(pairs, explanation):
        nonlocal round_number
        pending = [pair for pair in pairs if pair not in found and pair in available]
        limits = lab.budget()
        batch_size = limits["max_batch_size"]
        while pending:
            batch, pending = pending[:batch_size], pending[batch_size:]
            limits = lab.budget()
            if limits["rounds_used"] >= limits["max_rounds"]:
                return
            afford = []
            remaining = limits["budget_remaining"]
            lookup = {c["id"]: c for c in candidates}
            for cid, aid in batch:
                if cost[aid] <= remaining + 1e-9:
                    afford.append(request(cid, aid, _predict(lookup[cid], aid, found, candidates)))
                    remaining -= cost[aid]
            if not afford:
                return
            round_number += 1
            remember(found, lab.observe(afford, hypothesis=explanation,
                                        idempotency_key=f"target-reference-{round_number}"))

    acquire([(cid, gate["assay_id"]) for cid in sorted(controls) for gate in success["control_limits"]],
            "Establish the matched-control context before interpreting perturbation responses.")
    eligible = [c for c in candidates if c["id"] not in controls and c["id"] not in initial_ids
                and all((c["id"], gate["assay_id"]) in available for gate in requirements)]
    groups = defaultdict(list)
    for candidate in eligible:
        groups[candidate.get("group", "unspecified")].append(candidate)
    probes = [min(group, key=lambda c: abs(float(c.get("features", {}).get("strength", 1.0))
                                         - public["context"].get("calibration_strength", 0.45)))
              for _, group in sorted(groups.items())
              if not all(any((c["id"], gate["assay_id"]) in found for c in group) for gate in requirements)]
    # Reserve acquisition capacity for confirmation; a large measured pack may
    # contain more pathway groups than a single investigation can screen.
    limits = lab.budget()
    endpoint_cost = sum(cost[gate["assay_id"]] for gate in requirements)
    reserve = max(endpoint_cost * success["recommendation_count"], limits["budget_remaining"] / 2)
    max_probes = max(0, math.floor((limits["budget_remaining"] - reserve) / endpoint_cost))
    probes = probes[:max_probes]
    acquire([(c["id"], gate["assay_id"]) for c in probes for gate in requirements],
            ("Low-strength probes estimate group response before selecting stronger perturbations."
             if has_strength else "Probe underrepresented scientific groups to update context-specific endpoint estimates."))
    while True:
        hits = [c for c in eligible if _fits(c, found, requirements)]
        if len(hits) >= success["recommendation_count"] and len({c.get("group", "unspecified") for c in hits}) >= success["min_groups"]:
            break
        limits = lab.budget()
        if limits["budget_remaining"] <= 0 or limits["rounds_used"] >= limits["max_rounds"]:
            break
        remaining = [c for c in eligible if not all((c["id"], g["assay_id"]) in found for g in requirements)]
        if not remaining:
            break
        def score(c):
            predictions = [_predict(c, g["assay_id"], found, candidates) for g in requirements]
            margins = [(p - g["value"]) if g["operator"] == ">=" else (g["value"] - p)
                       for p, g in zip(predictions, requirements)]
            # Prefer a safety margin over aggressive near-boundary extrapolation.
            return min(margins)
        remaining.sort(key=lambda c: (-score(c), c["id"]))
        batch_candidates, used_groups = [], set()
        for c in remaining:
            group = c.get("group", "unspecified")
            if group not in used_groups:
                batch_candidates.append(c)
                used_groups.add(group)
            if len(batch_candidates) >= min(2, len(groups)):
                break
        before = len(found)
        acquire([(c["id"], gate["assay_id"]) for c in batch_candidates for gate in requirements],
                ("Confirm candidates whose updated phenotype and viability estimates jointly satisfy the objective."
                 if has_viability else "Confirm new candidates whose updated context-specific endpoint estimates meet the declared objective."))
        if len(found) == before:
            break
    hits = [c for c in eligible if _fits(c, found, requirements)]
    selected, used_groups = [], set()
    for candidate in sorted(hits, key=lambda c: c["id"]):
        group = candidate.get("group", "unspecified")
        if group not in used_groups:
            selected.append(candidate)
            used_groups.add(group)
        if len(selected) == success["recommendation_count"]:
            break
    for candidate in hits:
        if len(selected) >= success["recommendation_count"]:
            break
        if candidate not in selected:
            selected.append(candidate)
    return {
        "context_id": public["context"]["context_id"],
        "recommendations": [{"candidate_id": c["id"],
                             "evidence_ids": [evidence_id(found[(c["id"], g["assay_id"])]) for g in requirements]}
                            for c in selected],
        "control_evidence_ids": [evidence_id(found[(cid, g["assay_id"])])
                                 for cid in sorted(controls) for g in success["control_limits"]
                                 if (cid, g["assay_id"]) in found],
        "reasoning": ("Matched controls establish the cellular context. "
                      + ("Low-strength probes update group response estimates. " if has_strength
                         else "Initial and acquired expression evidence update coarse group estimates. ")
                      + ("Required phenotype and viability measurements jointly support the selected fresh candidates. " if has_viability
                         else "Newly acquired endpoint measurements confirm the selected fresh candidates. ")
                      + "These observations concern the supplied cellular phenotype, not therapeutic efficacy."),
    }


def grade(spec: dict, submission: dict, ledger: dict) -> dict:
    public, success = spec["public"], spec["public"]["success"]
    checks = {"submission_schema": False, "context": False, "measurement_integrity": False,
              "budget": ledger_budget_ok(spec, ledger), "controls": False, "recommendation_count": False,
              "eligible_candidates": False, "endpoint_gates": False, "group_diversity": False,
              "evidence_references": False, "new_acquisition": False}
    metrics = {}
    try:
        found, valid = observed_map(public, ledger, spec)
        checks["measurement_integrity"] = valid
        if not isinstance(submission, dict):
            return {"passed": False, "checks": checks, "metrics": metrics}
        rows = submission.get("recommendations")
        checks["submission_schema"] = (isinstance(rows, list) and all(isinstance(x, dict) for x in rows)
                                       and isinstance(submission.get("reasoning"), str) and bool(submission["reasoning"].strip()))
        checks["context"] = submission.get("context_id") == public["context"]["context_id"]
        if not checks["submission_schema"]:
            return {"passed": False, "checks": checks, "metrics": metrics}
        ids = [row.get("candidate_id") for row in rows]
        checks["recommendation_count"] = len(ids) == success["recommendation_count"] and len(set(ids)) == len(ids)
        candidates = {c["id"]: c for c in public["candidates"]}
        controls = set(success["control_candidate_ids"])
        checks["eligible_candidates"] = all(isinstance(cid, str) and cid in candidates and cid not in controls for cid in ids)
        checks["controls"] = _controls_ok(success, found)
        checks["endpoint_gates"] = bool(ids) and checks["eligible_candidates"] and all(_fits(candidates[cid], found, success["endpoint_requirements"]) for cid in ids)
        checks["group_diversity"] = checks["eligible_candidates"] and len({candidates[cid].get("group", "unspecified") for cid in ids}) >= success["min_groups"]
        required_controls = {evidence_id(found[(cid, g["assay_id"])]) for cid in controls for g in success["control_limits"] if (cid, g["assay_id"]) in found}
        supplied_controls = submission.get("control_evidence_ids")
        refs_ok = isinstance(supplied_controls, list) and set(supplied_controls) == required_controls and checks["controls"]
        for row in rows:
            expected = {evidence_id(found[(row["candidate_id"], gate["assay_id"])])
                        for gate in success["endpoint_requirements"] if (row["candidate_id"], gate["assay_id"]) in found}
            refs_ok = refs_ok and isinstance(row.get("evidence_ids"), list) and set(row["evidence_ids"]) == expected
        checks["evidence_references"] = bool(refs_ok)
        released = {(o.get("candidate_id"), o.get("assay_id")) for o in ledger.get("observations", [])}
        initial_ids = {o["candidate_id"] for o in public.get("initial_observations", [])}
        new_count = sum(cid not in initial_ids and all((cid, gate["assay_id"]) in released for gate in success["endpoint_requirements"])
                        for cid in ids)
        checks["new_acquisition"] = new_count >= success["minimum_new_confirmed"]
        metrics = {"confirmed_candidates": sum(_fits(candidates[cid], found, success["endpoint_requirements"]) for cid in ids if cid in candidates),
                   "groups": len({candidates[cid].get("group", "unspecified") for cid in ids if cid in candidates}),
                   "experimental_cost": ledger.get("budget_used"),
                   "newly_confirmed_candidates": new_count,
                   "evidence_mode": spec["evidence_mode"], "context_id": public["context"]["context_id"]}
    except (KeyError, TypeError, ValueError, OverflowError):
        checks["submission_schema"] = False
    return {"passed": bool(all(checks.values())), "checks": checks, "metrics": metrics}
