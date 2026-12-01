"""Shared, standard-library mechanics for finite molecular experiment campaigns.

The learner functions accept only the public view and the lab API. The builder
and grader may inspect private records; no learner calls either of them.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import random
from typing import Any


SUBMISSION_SCHEMA = "scitmax.molecular_submission.v1"


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def opaque_id(family: str, seed: int, index: int) -> str:
    return "c_" + digest([family, seed, index])[:14]


def normalized_context(candidates: list[dict], context: dict | None = None) -> dict:
    context = copy.deepcopy(context or {})
    if not candidates or len(candidates) > 512:
        raise ValueError("A CPU campaign requires 1 to 512 candidates; partition larger source packs before compiling an episode.")
    features = candidates[0].get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("Candidates require a nonempty numeric features dictionary.")
    names = context.get("feature_names", sorted(features))
    if not isinstance(names, list) or len(names) != len(set(names)) or set(names) != set(features):
        raise ValueError("feature_names must name every feature exactly once.")
    if len(names) > 24:
        raise ValueError("The CPU reference supports at most 24 base features.")
    for candidate in candidates:
        if not isinstance(candidate.get("id"), str) or not candidate["id"]:
            raise ValueError("Candidate IDs must be nonempty strings.")
        row = candidate.get("features")
        if not isinstance(row, dict) or set(row) != set(names) or not all(finite(v) for v in row.values()):
            raise ValueError("Every candidate must have the same finite numeric feature schema.")
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be unique.")
    scaling = context.get("feature_scaling", {})
    if not scaling:
        for name in names:
            values = [float(c["features"][name]) for c in candidates]
            center = sum(values) / len(values)
            scale = math.sqrt(sum((x - center) ** 2 for x in values) / len(values)) or 1.0
            scaling[name] = {"center": center, "scale": scale}
    if set(scaling) != set(names):
        raise ValueError("feature_scaling must cover the feature schema.")
    for setting in scaling.values():
        if not isinstance(setting, dict) or not finite(setting.get("center")) or not finite(setting.get("scale")) or setting["scale"] <= 0:
            raise ValueError("Feature scales must be finite and positive.")
    interactions = context.get("interactions", [])
    if not isinstance(interactions, list) or len(interactions) > 24:
        raise ValueError("At most 24 declared pairwise interactions are supported.")
    for pair in interactions:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(n not in names for n in pair):
            raise ValueError("Each interaction must name two public features.")
    context.update(feature_names=names, feature_scaling=scaling, interactions=interactions)
    return context


def vector(candidate: dict, context: dict) -> list[float]:
    values = {
        name: (candidate["features"][name] - context["feature_scaling"][name]["center"])
        / context["feature_scaling"][name]["scale"]
        for name in context["feature_names"]
    }
    return [1.0] + [values[n] for n in context["feature_names"]] + [values[a] * values[b] for a, b in context["interactions"]]


def distance(a: dict, b: dict, public: dict) -> float:
    names = public["context"]["feature_names"]
    if public["success"].get("distance_metric") == "sequence_hamming":
        return float(sum(x != y for x, y in zip(a["sequence"], b["sequence"])))
    if public["success"].get("distance_metric") == "hamming":
        return float(sum(a["features"][n] != b["features"][n] for n in names))
    scaling = public["context"]["feature_scaling"]
    return math.sqrt(sum(((a["features"][n] - b["features"][n]) / scaling[n]["scale"]) ** 2 for n in names))


def within(value: float, bounds: dict) -> bool:
    return ("lower" not in bounds or value >= bounds["lower"]) and ("upper" not in bounds or value <= bounds["upper"])


def feature_eligible(candidate: dict, public: dict) -> bool:
    return all(within(candidate["features"][name], bounds) for name, bounds in public["success"].get("feature_bounds", {}).items())


def validate_success(success: dict, assays: list[dict], context: dict) -> dict:
    success = copy.deepcopy(success)
    count = success.get("required_count")
    if type(count) is not int or not 1 <= count <= 5:
        raise ValueError("required_count must be an integer from 1 to 5.")
    bounds = success.get("assay_bounds")
    if not isinstance(bounds, dict) or set(bounds) != {a["id"] for a in assays}:
        raise ValueError("assay_bounds must define the exact required endpoint panel.")
    for condition in list(bounds.values()) + list(success.get("feature_bounds", {}).values()):
        if not isinstance(condition, dict) or not condition or not set(condition) <= {"lower", "upper"}:
            raise ValueError("Bounds must contain lower and/or upper, without other operators.")
        if not all(finite(v) for v in condition.values()) or condition.get("lower", -math.inf) > condition.get("upper", math.inf):
            raise ValueError("Bounds must be finite and ordered.")
    if not set(success.get("feature_bounds", {})) <= set(context["feature_names"]):
        raise ValueError("Feature bounds may only reference public features.")
    success.setdefault("min_new_recommendations", count)
    if type(success["min_new_recommendations"]) is not int or not 1 <= success["min_new_recommendations"] <= count:
        raise ValueError("At least one recommendation must require newly acquired evidence.")
    success.setdefault("min_pairwise_distance", 0.0)
    if not finite(success["min_pairwise_distance"]) or success["min_pairwise_distance"] < 0:
        raise ValueError("Minimum pairwise distance must be nonnegative.")
    success.setdefault("distance_metric", "normalized_euclidean")
    if success["distance_metric"] not in {"hamming", "sequence_hamming", "normalized_euclidean"}:
        raise ValueError("Unsupported diversity metric.")
    return success


def assay_map(assays: list[dict]) -> dict[str, dict]:
    if not isinstance(assays, list) or not assays or len(assays) > 4:
        raise ValueError("A molecular campaign requires one to four assays.")
    answer = {}
    for assay in assays:
        if not isinstance(assay, dict) or not isinstance(assay.get("id"), str) or not assay["id"]:
            raise ValueError("Assays require nonempty IDs.")
        if assay["id"] in answer or not isinstance(assay.get("unit"), str) or not assay["unit"]:
            raise ValueError("Assay IDs must be unique and units explicit.")
        if not finite(assay.get("cost")) or assay["cost"] <= 0:
            raise ValueError("Assay costs must be finite and positive.")
        for key in ("prior_mean", "prior_scale", "noise_scale"):
            if key in assay and not finite(assay[key]):
                raise ValueError("Assay model scales must be finite.")
        if assay.get("noise_scale", 1) <= 0 or assay.get("prior_scale", 1) <= 0:
            raise ValueError("Assay model scales must be positive.")
        answer[assay["id"]] = assay
    return answer


def canonical_observation(spec: dict, cid: str, aid: str, *, cost: float = 0.0) -> dict:
    raw = spec["private"]["outcomes"][cid][aid]
    assay = next(a for a in spec["public"]["assays"] if a["id"] == aid)
    if isinstance(raw, dict):
        value = raw["value"]
        source_record_id = raw["source_record_id"]
    else:
        value = raw
        source_record_id = f"{spec['provenance']['source_id']}:{cid}:{aid}"
    return {
        "candidate_id": cid, "assay_id": aid, "value": value,
        "unit": assay["unit"], "source_record_id": source_record_id,
        "observation_kind": "simulated" if spec["evidence_mode"] == "simulation" else "historical_measurement",
        "cost": cost,
    }


def make_public_contract(public: dict) -> None:
    public["submission_example"] = {
        "schema_version": SUBMISSION_SCHEMA,
        "recommendations": [{"candidate_id": f"<distinct candidate {i + 1} from the supplied pool>", "evidence": [
            {"assay_id": assay["id"], "source_record_id": "<record id returned by the lab>",
             "value": 0.0, "unit": assay["unit"]} for assay in public["assays"]
        ]} for i in range(public["success"]["required_count"])],
        "reasoning": "Explain the measured decision, binding constraints, and uncertainty in the model used to choose experiments.",
    }
    public["submission_requirements"] = [
        f"Use schema_version {SUBMISSION_SCHEMA}; exactly {public['success']['required_count']} distinct recommendations.",
        "Each recommendation has candidate_id and evidence, with one record for EVERY assay in success.assay_bounds, including assay_id, source_record_id, the unchanged measured value, and exact unit. Optional evidence_id must match the returned lab record.",
        "Use only candidate identities from the supplied pool. Every cited endpoint must have been released in initial_observations or by the lab in this episode.",
        "All assay bounds, feature bounds, minimum pairwise distance and min_new_recommendations in success are mandatory, inclusive binary gates.",
        "A new recommendation has at least one required endpoint acquired after the initial data. Re-requesting an initial record does not count.",
        "reasoning must be a nonempty string. It documents the scientific decision; an eloquent rationale cannot override a failed numerical gate.",
        "Submit no additional top-level or recommendation keys. The example is a schema illustration, not a valid solution.",
    ]


def diverse_selection(public: dict, observed: dict[tuple[str, str], dict], max_acquisition_cost: float | None = None) -> list[str]:
    """Choose only fully measured feasible candidates; never uses hidden values."""
    success = public["success"]
    initial = {(r["candidate_id"], r["assay_id"]) for r in public["initial_observations"]}
    assay_costs = {assay["id"]: assay["cost"] for assay in public["assays"]}
    acquisition_costs = {candidate["id"]: sum(assay_costs[aid] for aid in success["assay_bounds"] if (candidate["id"], aid) not in initial) for candidate in public["candidates"]}
    candidates = []
    for candidate in public["candidates"]:
        cid = candidate["id"]
        if not feature_eligible(candidate, public):
            continue
        if all((cid, aid) in observed and within(observed[cid, aid]["value"], limits) for aid, limits in success["assay_bounds"].items()):
            new = any((cid, aid) not in initial for aid in success["assay_bounds"])
            candidates.append((candidate, new))
    candidates.sort(key=lambda c: (not c[1], c[0]["id"]))
    needed = success["required_count"]
    search_steps = 0

    def search(start: int, selected: list[tuple[dict, bool]]) -> list[str]:
        nonlocal search_steps
        if len(selected) == needed:
            return [c["id"] for c, _ in selected] if sum(new for _, new in selected) >= success["min_new_recommendations"] else []
        if len(candidates) - start < needed - len(selected):
            return []
        for i in range(start, len(candidates)):
            search_steps += 1
            if search_steps > 50_000:
                return []
            candidate, new = candidates[i]
            if max_acquisition_cost is not None and sum(acquisition_costs[c["id"]] for c, _ in selected) + acquisition_costs[candidate["id"]] > max_acquisition_cost + 1e-9:
                continue
            if all(distance(candidate, old, public) + 1e-12 >= success["min_pairwise_distance"] for old, _ in selected):
                found = search(i + 1, selected + [(candidate, new)])
                if found:
                    return found
        return []

    return search(0, [])


def finish_instance(spec: dict, initial_ids: list[str], lab_settings: dict) -> dict:
    public = spec["public"]
    public["context"] = normalized_context(public["candidates"], public.get("context"))
    if "difficulty" in public["context"]:
        public["context"]["difficulty"] = {"easy": "foundation", "hard": "challenge"}.get(public["context"]["difficulty"], public["context"]["difficulty"])
    assays = assay_map(public["assays"])
    public["success"] = validate_success(public["success"], public["assays"], public["context"])
    if public["success"]["distance_metric"] == "sequence_hamming":
        sequences = [candidate.get("sequence") for candidate in public["candidates"]]
        if any(not isinstance(sequence, str) or not sequence for sequence in sequences) or len({len(sequence) for sequence in sequences}) != 1:
            raise ValueError("Sequence Hamming diversity requires nonempty aligned sequences of identical length.")
    candidate_ids = {c["id"] for c in public["candidates"]}
    if len(set(initial_ids)) != len(initial_ids) or not set(initial_ids) <= candidate_ids:
        raise ValueError("Initial candidate IDs must be unique members of the pool.")
    public["initial_observations"] = []
    for candidate in public["candidates"]:
        cid = candidate["id"]
        candidate["available_assays"] = sorted(spec["private"]["outcomes"].get(cid, {}))
        if cid in initial_ids:
            public["initial_observations"].extend(canonical_observation(spec, cid, aid) for aid in candidate["available_assays"])
    lab = {"max_batch_size": 4, "max_requests": 128, "repeat_policy": "same_record_no_new_information", **lab_settings}
    if not finite(lab.get("budget")) or lab["budget"] <= 0:
        raise ValueError("A finite positive budget is required.")
    for key in ("max_rounds", "max_batch_size", "max_requests"):
        if type(lab.get(key)) is not int or lab[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if lab["repeat_policy"] != "same_record_no_new_information":
        raise ValueError("Stored replay cannot create independent repeat measurements.")
    spec["lab"] = lab
    all_observed = {
        (cid, aid): canonical_observation(spec, cid, aid)
        for cid, values in spec["private"]["outcomes"].items() for aid in values
    }
    witness = diverse_selection(public, all_observed, lab["budget"])
    if not witness:
        raise ValueError("Source pack has no evidence-supported diverse solution found within its budget and bounded witness search after the initial partition.")
    initial = {(r["candidate_id"], r["assay_id"]) for r in public["initial_observations"]}
    minimum_cost = sum(assays[aid]["cost"] for cid in witness for aid in public["success"]["assay_bounds"] if (cid, aid) not in initial)
    if minimum_cost > lab["budget"] + 1e-9:
        raise ValueError("Even the feasibility witness cannot be acquired within the declared budget.")
    # Private witness validates existence, and is intentionally never used by reference().
    spec["private"]["feasibility_witness"] = witness
    make_public_contract(public)
    spec["instance_id"] = spec.get("instance_id") or f"{spec['family_id']}-{digest([spec['seed'], spec['provenance'], public, lab])[:16]}"
    return spec


def measured_instance(family_id: str, domain: str, field: str, title: str, seed: int, pack: dict, difficulty: str, *, minimum_assays: int, maximum_assays: int, interval: bool = False) -> dict:
    if not isinstance(pack, dict) or pack.get("schema_version") != "scitmax.pack.v1" or pack.get("family_id") != family_id or pack.get("evidence_mode") != "measured_replay":
        raise ValueError("Expected a compatible scitmax.pack.v1 measured_replay pack.")
    provenance = copy.deepcopy(pack.get("provenance", {}))
    for key in ("source_id", "licence", "source_url", "source_release", "source_checksum"):
        if not isinstance(provenance.get(key), str) or not provenance[key]:
            raise ValueError(f"Measured provenance requires {key}.")
    if provenance["source_id"] != pack.get("source_id"):
        raise ValueError("Pack and provenance source_id must match.")
    provenance["observation_kind"] = "historical_measurement"
    candidates = copy.deepcopy(pack.get("candidates", []))
    context = normalized_context(candidates, pack.get("context"))
    assays = copy.deepcopy(pack.get("assays", []))
    amap = assay_map(assays)
    if not minimum_assays <= len(assays) <= maximum_assays:
        raise ValueError(f"This family requires {minimum_assays} to {maximum_assays} assays.")
    success = validate_success(pack.get("success", {}), assays, context)
    if interval and any(not {"lower", "upper"} <= set(b) for b in success["assay_bounds"].values()):
        raise ValueError("The protein property family requires a two-sided target interval.")
    ids = {c["id"] for c in candidates}
    outcomes: dict[str, dict] = {cid: {} for cid in ids}
    for record in pack.get("observations", []):
        cid, aid = record.get("candidate_id"), record.get("assay_id")
        if cid not in ids or aid not in amap or aid in outcomes[cid]:
            raise ValueError("Observation pairs must be unique and refer to defined candidates/assays.")
        if not finite(record.get("value")) or record.get("unit") != amap[aid]["unit"]:
            raise ValueError("Measured observations require finite values in the exact declared endpoint unit.")
        if record.get("relation", "=") not in {"=", "eq"} or record.get("quality", "valid") not in {"valid", "accepted", "ok"}:
            raise ValueError("Censored or failed records need a separate explicitly modeled family, not exact-value replay.")
        if not isinstance(record.get("source_record_id"), str) or not record["source_record_id"]:
            raise ValueError("Every measurement requires its original source_record_id.")
        outcomes[cid][aid] = {"value": record["value"], "unit": record["unit"], "source_record_id": record["source_record_id"]}
    eligible = [c["id"] for c in candidates if set(amap) <= set(outcomes[c["id"]])]
    if len(eligible) < success["required_count"] + 2:
        raise ValueError("Insufficient complete endpoint coverage for calibration and acquired recommendations.")
    initial_ids = pack.get("initial_candidate_ids")
    if initial_ids is None:
        random.Random(seed).shuffle(eligible)
        initial_count = context.get("initial_count", max(2, len(context["feature_names"]) // 2))
        if type(initial_count) is not int or initial_count < 1 or initial_count > len(eligible) - success["required_count"]:
            raise ValueError("initial_count must leave enough complete candidates for newly acquired recommendations.")
        initial_ids = eligible[:initial_count]
    if not isinstance(initial_ids, list) or not initial_ids:
        raise ValueError("Measured replay requires a nonempty initial calibration partition.")
    cost_per_panel = sum(a["cost"] for a in assays)
    query_cost = sum(amap[aid]["cost"] for cid, values in outcomes.items() if cid not in initial_ids for aid in values)
    settings = {"budget": min(query_cost, cost_per_panel * (len(context["feature_names"]) + len(context["interactions"]) + success["required_count"] + 3)), "max_rounds": 64, **context.pop("lab", {})}
    if not finite(settings["budget"]) or settings["budget"] <= 0:
        raise ValueError("Measured campaign budget must be finite and positive.")
    budget_multiplier = {"foundation": 1.25, "easy": 1.25, "challenge": 0.75, "hard": 0.75}.get(difficulty, 1.0)
    settings["budget"] *= budget_multiplier
    context["difficulty"] = difficulty
    context["difficulty_budget_multiplier"] = budget_multiplier
    context["measurement_scope"] = "Exact source-recorded candidate/assay/context pairs only; absence is unavailable, and repeated acquisition returns the same stored measurement."
    public = {
        "title": title, "objective": "Design an adaptive acquisition campaign and recommend a diverse panel supported by acquired historical endpoint records.",
        "instructions": [
            "Inspect public features and initial measurements; fit or revise a model before allocating the finite assay budget.",
            "Use available_assays to identify the recorded endpoint coverage. Unrecorded pairs cannot be tested in this replay world.",
            "Submit a pre-result prediction.mean with each lab experiment. Acquire every required endpoint for the final panel.",
            "Thresholds apply to the stored assay measurement in its stated context; they are not claims about prospective biological or therapeutic performance.",
            "Reported values are single stored records (possibly source-aggregated); repeat calls do not create independent replicates or new uncertainty estimates.",
        ],
        "candidates": candidates, "assays": assays, "context": context, "success": success,
    }
    return finish_instance({
        "schema_version": "scitmax.instance.v1", "family_id": family_id, "family_version": "1.0.0", "seed": seed,
        "domain": domain, "field": field, "evidence_mode": "measured_replay", "public": public,
        "private": {"outcomes": outcomes}, "provenance": provenance,
    }, initial_ids, settings)


def simulation_provenance(family_id: str, seed: int, outcomes: dict) -> dict:
    return {
        "source_id": f"scitmax-generated-{family_id}", "observation_kind": "simulated", "licence": "CC0-1.0 (generated fixture data only)",
        "source_url": "urn:scitmax:generated-fixture:" + family_id, "source_release": "1.0.0", "source_checksum": digest(outcomes),
        "simulator_version": family_id + "/1.0.0", "generated": True,
        "description": "Artificial finite experimental landscape generated for software validation; no physical measurements, clinical efficacy, or real-laboratory calibration is implied.",
    }


def inverse_and_rank(matrix: list[list[float]]) -> tuple[list[list[float]], int]:
    n = len(matrix)
    augmented = [list(row) + [float(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    rank = 0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(augmented[r][col]))
        if abs(augmented[pivot][col]) < 1e-12:
            continue
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        divisor = augmented[col][col]
        augmented[col] = [x / divisor for x in augmented[col]]
        for row in range(n):
            if row != col:
                factor = augmented[row][col]
                augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[col])]
        rank += 1
    return [row[n:] for row in augmented], rank


def row_rank(rows: list[list[float]]) -> int:
    if not rows:
        return 0
    matrix = [list(row) for row in rows]
    pivot_row = 0
    for col in range(len(matrix[0])):
        pivot = max(range(pivot_row, len(matrix)), key=lambda r: abs(matrix[r][col]), default=None)
        if pivot is None or abs(matrix[pivot][col]) < 1e-9:
            continue
        matrix[pivot_row], matrix[pivot] = matrix[pivot], matrix[pivot_row]
        scale = matrix[pivot_row][col]
        matrix[pivot_row] = [v / scale for v in matrix[pivot_row]]
        for i in range(pivot_row + 1, len(matrix)):
            scale = matrix[i][col]
            matrix[i] = [a - scale * b for a, b in zip(matrix[i], matrix[pivot_row])]
        pivot_row += 1
        if pivot_row == len(matrix):
            break
    return pivot_row


def fit_model(public: dict, observed: dict, aid: str, vectors: dict) -> dict:
    assay = next(a for a in public["assays"] if a["id"] == aid)
    records = [r for (cid, endpoint), r in observed.items() if endpoint == aid]
    n = len(next(iter(vectors.values())))
    prior = assay.get("prior_mean", sum(r["value"] for r in records) / len(records) if records else 0.0)
    noise = assay.get("noise_scale", 0.1)
    prior_scale = assay.get("prior_scale", max(1.0, abs(prior)))
    ridge = max(1e-9, (noise / prior_scale) ** 2)
    matrix = [[ridge * float(i == j) for j in range(n)] for i in range(n)]
    target = [0.0] * n
    rows = []
    for record in records:
        x = vectors[record["candidate_id"]]
        rows.append(x)
        y = record["value"] - prior
        for i in range(n):
            target[i] += x[i] * y
            for j in range(n):
                matrix[i][j] += x[i] * x[j]
    inv, _ = inverse_and_rank(matrix)
    coefficients = [sum(a * b for a, b in zip(row, target)) for row in inv]
    observed_rank = row_rank(rows)
    if len(records) > observed_rank:
        residual_sum = sum((r["value"] - prior - sum(a * b for a, b in zip(coefficients, vectors[r["candidate_id"]]))) ** 2 for r in records)
        noise = max(noise, math.sqrt(residual_sum / max(1, len(records) - observed_rank)))
    endpoint_vectors = [vectors[c["id"]] for c in public["candidates"] if aid in c.get("available_assays", (aid,))]
    return {"prior": prior, "noise": noise, "coefficients": coefficients, "inverse": inv, "rank": observed_rank, "dimension": row_rank(endpoint_vectors)}


def predict(model: dict, x: list[float]) -> tuple[float, float, float]:
    mean = model["prior"] + sum(a * b for a, b in zip(model["coefficients"], x))
    leverage = max(0.0, sum(x[i] * sum(model["inverse"][i][j] * x[j] for j in range(len(x))) for i in range(len(x))))
    return mean, model["noise"] * math.sqrt(1.0 + leverage), leverage


def probability(mean: float, sd: float, bounds: dict) -> float:
    sd = max(sd, 1e-9)
    cdf = lambda x: (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
    low = cdf((bounds["lower"] - mean) / sd) if "lower" in bounds else 0.0
    high = cdf((bounds["upper"] - mean) / sd) if "upper" in bounds else 1.0
    return max(0.0, min(1.0, high - low))


def reference_campaign(public: dict, lab: Any) -> dict:
    """A small Bayesian linear/epistatic learner, acquiring labels only via lab.

    First identify underdetermined directions by predictive leverage, then
    update after every result and screen/completely measure promising panels.
    This is a transparent baseline, not an oracle or a claim of optimal design.
    """
    observed = {(r["candidate_id"], r["assay_id"]): copy.deepcopy(r) for r in public["initial_observations"]}
    candidates = {c["id"]: c for c in public["candidates"]}
    vectors = {cid: vector(c, public["context"]) for cid, c in candidates.items()}
    assays = {a["id"]: a for a in public["assays"]}
    bounds = public["success"]["assay_bounds"]
    availability = {(c["id"], aid) for c in public["candidates"] for aid in c.get("available_assays", assays)}
    trace = []
    for step in range(128):
        selected = diverse_selection(public, observed)
        if selected:
            break
        budget = lab.budget()
        if budget["budget_remaining"] <= 0 or budget["rounds_used"] >= budget["max_rounds"]:
            break
        models = {aid: fit_model(public, observed, aid, vectors) for aid in assays}
        available = [(cid, aid) for cid, aid in availability if (cid, aid) not in observed and assays[aid]["cost"] <= budget["budget_remaining"] + 1e-9]
        if not available:
            break
        underdetermined = [(cid, aid) for cid, aid in available if models[aid]["rank"] < models[aid]["dimension"]]
        mode = "identify an uncertain model direction"
        if underdetermined:
            cid, aid = max(underdetermined, key=lambda pair: (predict(models[pair[1]], vectors[pair[0]])[2] / assays[pair[1]]["cost"], pair))
        else:
            options = []
            partial_panel = []
            for panel_size in range(public["success"]["required_count"] - 1, 0, -1):
                partial_public = {**public, "success": {**public["success"], "required_count": panel_size, "min_new_recommendations": min(panel_size, public["success"]["min_new_recommendations"])}}
                partial_panel = diverse_selection(partial_public, observed)
                if partial_panel:
                    break
            for cid, candidate in candidates.items():
                if not feature_eligible(candidate, public) or not all((cid, aid) in availability for aid in bounds):
                    continue
                if any((cid, aid) in observed and not within(observed[cid, aid]["value"], limit) for aid, limit in bounds.items()):
                    continue
                pending = [aid for aid in bounds if (cid, aid) not in observed]
                remaining_cost = sum(assays[aid]["cost"] for aid in pending)
                if not pending or remaining_cost > budget["budget_remaining"] + 1e-9:
                    continue
                chances = {aid: probability(*predict(models[aid], vectors[cid])[:2], bounds[aid]) for aid in pending}
                chance = math.prod(chances.values())
                # An extra hit is useful only if it can extend a diverse panel.
                # Prefer extensions of a currently observed partial panel, while
                # allowing alternatives when that partial choice is a dead end.
                extends_panel = all(distance(candidate, candidates[old], public) + 1e-12 >= public["success"]["min_pairwise_distance"] for old in partial_panel)
                diversity_weight = 1.0 if extends_panel else 0.02
                # Cheap, likely disqualifying assays are useful first screens.
                next_assay = max(pending, key=lambda aid: ((1.0 - chances[aid] + 0.01) / assays[aid]["cost"], aid))
                options.append((diversity_weight * chance / remaining_cost, cid, next_assay))
            if options:
                _, cid, aid = max(options)
                mode = "complete a predicted feasible panel while screening its limiting endpoint"
            else:
                # Additional measured information may still correct a wrong model.
                cid, aid = max(available, key=lambda pair: (predict(models[pair[1]], vectors[pair[0]])[2] / assays[pair[1]]["cost"], pair))
                mode = "reassess uncertainty after predicted feasibility became insufficient"
        mean, sd, _ = predict(models[aid], vectors[cid])
        result = lab.observe(
            [{"candidate_id": cid, "assay_id": aid, "prediction": {"mean": mean}}],
            hypothesis=f"{mode}; current {aid} forecast {mean:.6g} +/- {sd:.6g} {assays[aid]['unit']}. Model uncertainty is not experimental replication.",
            idempotency_key=f"reference-{step}",
        )
        for record in result:
            observed[record["candidate_id"], record["assay_id"]] = record
        trace.append((aid, mode))
    selected = diverse_selection(public, observed)
    recommendations = []
    for cid in selected:
        evidence = []
        for aid in bounds:
            record = observed[cid, aid]
            item = {key: record[key] for key in ("assay_id", "source_record_id", "value", "unit")}
            if record.get("evidence_id"):
                item["evidence_id"] = record["evidence_id"]
            evidence.append(item)
        recommendations.append({"candidate_id": cid, "evidence": evidence})
    return {
        "schema_version": SUBMISSION_SCHEMA, "recommendations": recommendations,
        "reasoning": f"Updated separate endpoint models after {len(trace)} acquisitions using only released records and public features. Acquisitions identified uncertain feature directions, then screened/completed feasible panels. Every recommendation satisfies all measured endpoint bounds and the declared diversity rule. Stored records support this finite campaign only; predictive uncertainty does not turn repeated records into independent experiments." if selected else "The budget was exhausted without a fully evidence-supported panel; no unsupported candidate is claimed.",
    }


def grade_campaign(spec: dict, submission: dict, ledger: dict) -> dict:
    checks = {key: False for key in ("submission_schema", "candidate_identity", "authoritative_ledger", "budget_and_rounds", "complete_acquired_evidence", "endpoint_and_feature_constraints", "diversity", "new_recommendations")}
    metrics: dict[str, Any] = {}
    if not isinstance(submission, dict) or not isinstance(ledger, dict):
        return {"passed": False, "checks": checks, "metrics": metrics}
    if ledger.get("health") == "infrastructure_error":
        raise RuntimeError("Cannot grade a campaign with an infrastructure error.")
    public = spec["public"]
    bounds = public["success"]["assay_bounds"]
    assays = {a["id"]: a for a in public["assays"]}
    candidates = {c["id"]: c for c in public["candidates"]}
    initial = {(r["candidate_id"], r["assay_id"]) for r in public["initial_observations"]}
    try:
        recommendations = submission.get("recommendations")
        schema_ok = set(submission) == {"schema_version", "recommendations", "reasoning"} and submission.get("schema_version") == SUBMISSION_SCHEMA and isinstance(submission.get("reasoning"), str) and 0 < len(submission["reasoning"].strip()) <= 8000 and isinstance(recommendations, list) and len(recommendations) == public["success"]["required_count"]
        if not schema_ok:
            return {"passed": False, "checks": checks, "metrics": metrics}
        ids = []
        for recommendation in recommendations:
            if not isinstance(recommendation, dict) or set(recommendation) != {"candidate_id", "evidence"} or not isinstance(recommendation["candidate_id"], str) or not isinstance(recommendation["evidence"], list):
                return {"passed": False, "checks": checks, "metrics": metrics}
            ids.append(recommendation["candidate_id"])
            if len(recommendation["evidence"]) != len(bounds):
                return {"passed": False, "checks": checks, "metrics": metrics}
            for record in recommendation["evidence"]:
                if not isinstance(record, dict) or not {"assay_id", "source_record_id", "value", "unit"} <= set(record) <= {"assay_id", "source_record_id", "value", "unit", "evidence_id"} or not finite(record.get("value")):
                    return {"passed": False, "checks": checks, "metrics": metrics}
        checks["submission_schema"] = True
        checks["candidate_identity"] = len(set(ids)) == len(ids) and set(ids) <= set(candidates)
        observations = ledger.get("observations")
        if not isinstance(observations, list):
            return {"passed": False, "checks": checks, "metrics": metrics}
        observed = {}
        ledger_ok = True
        for record in public["initial_observations"] + observations:
            if not isinstance(record, dict):
                ledger_ok = False
                continue
            pair = (record.get("candidate_id"), record.get("assay_id"))
            cid, aid = pair
            if cid not in candidates or aid not in spec["private"]["outcomes"].get(cid, {}) or not finite(record.get("value")):
                ledger_ok = False
                continue
            expected = canonical_observation(spec, cid, aid)
            if any(record.get(key) != expected[key] for key in ("unit", "source_record_id", "observation_kind")) or not math.isclose(record["value"], expected["value"], rel_tol=1e-12, abs_tol=1e-12):
                ledger_ok = False
                continue
            if pair in observed and observed[pair]["value"] != record["value"]:
                ledger_ok = False
            # Keep an acquired evidence ID when an initial record is replayed.
            observed[pair] = record
        checks["authoritative_ledger"] = ledger_ok
        acquired = set(observed) - initial
        calculated_cost = sum(assays[aid]["cost"] for _, aid in acquired)
        budget_used = ledger.get("budget_used")
        rounds = ledger.get("rounds_used")
        checks["budget_and_rounds"] = finite(budget_used) and budget_used >= 0 and math.isclose(budget_used, calculated_cost, rel_tol=1e-9, abs_tol=1e-9) and budget_used <= spec["lab"]["budget"] + 1e-9 and type(rounds) is int and 0 <= rounds <= spec["lab"]["max_rounds"] and (not acquired or rounds > 0) and len(acquired) <= rounds * spec["lab"]["max_batch_size"]
        evidence_ok = checks["candidate_identity"]
        constraints_ok = checks["candidate_identity"]
        for recommendation in recommendations:
            cid = recommendation["candidate_id"]
            evidence = recommendation["evidence"]
            if {r["assay_id"] for r in evidence} != set(bounds):
                evidence_ok = False
            for record in evidence:
                aid = record["assay_id"]
                actual = observed.get((cid, aid))
                if actual is None or any(record[key] != actual[key] for key in ("source_record_id", "unit")) or not math.isclose(record["value"], actual["value"], rel_tol=1e-12, abs_tol=1e-12) or ("evidence_id" in record and record["evidence_id"] != actual.get("evidence_id")):
                    evidence_ok = False
                if aid not in bounds or actual is None or not within(actual["value"], bounds[aid]):
                    constraints_ok = False
            if cid not in candidates or not feature_eligible(candidates[cid], public):
                constraints_ok = False
        checks["complete_acquired_evidence"] = evidence_ok
        checks["endpoint_and_feature_constraints"] = constraints_ok
        checks["diversity"] = checks["candidate_identity"] and all(distance(candidates[a], candidates[b], public) + 1e-12 >= public["success"]["min_pairwise_distance"] for a, b in itertools.combinations(ids, 2))
        new_count = sum(any((cid, aid) in acquired for aid in bounds) for cid in ids)
        checks["new_recommendations"] = new_count >= public["success"]["min_new_recommendations"]
        metrics.update(recommendation_count=len(ids), new_recommendations=new_count, acquired_pairs=len(acquired), budget_used=budget_used, budget_limit=spec["lab"]["budget"], rounds_used=rounds)
    except (KeyError, TypeError, ValueError, OverflowError):
        # Malformed submissions earn zero; infrastructure failures are raised above.
        pass
    return {"passed": all(checks.values()), "checks": checks, "metrics": metrics}
