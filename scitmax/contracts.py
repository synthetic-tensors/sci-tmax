"""Validation of scientific contracts before they enter a Harbor task."""
import re
from .io import canonical_bytes, finite

ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,160}$")
EVIDENCE_MODES = {"simulation", "measured_replay", "surrogate"}


def validate_instance(spec):
    if spec.get("schema_version") != "scitmax.instance.v1":
        raise ValueError("Unsupported instance schema")
    for key in ("family_id", "family_version", "domain", "field", "public", "private", "lab", "provenance"):
        if key not in spec:
            raise ValueError(f"Missing instance field: {key}")
    if spec.get("evidence_mode") not in EVIDENCE_MODES:
        raise ValueError("An explicit supported evidence_mode is required")
    public = spec["public"]
    if not public.get("objective") or not public.get("candidates") or not public.get("assays"):
        raise ValueError("Public objective, candidates and assays are required")
    for forbidden in ("private", "outcomes", "seed", "scenario_seed"):
        if forbidden in public:
            raise ValueError(f"Hidden authoring field in public contract: {forbidden}")
    candidates = public["candidates"]
    cids = [x["id"] for x in candidates]
    if len(cids) != len(set(cids)) or any(not ID.fullmatch(x) for x in cids):
        raise ValueError("Candidate IDs must be safe and unique")
    assays = public["assays"]
    aids = [x["id"] for x in assays]
    if len(aids) != len(set(aids)) or any(not ID.fullmatch(x) for x in aids):
        raise ValueError("Assay IDs must be safe and unique")
    for assay in assays:
        if not assay.get("unit") or not finite(assay.get("cost")) or assay["cost"] <= 0:
            raise ValueError("Assays require units and positive finite costs")
    for candidate in candidates:
        if any(k in candidate for k in ("target", "label", "measured_value", "hidden_outcomes")):
            raise ValueError("Do not copy source label columns into candidate features")
        features = candidate.get("features", {})
        if not isinstance(features, dict) or any(not finite(v) for v in features.values()):
            raise ValueError("Candidate features must be a finite numeric mapping")
    outcomes = spec["private"].get("outcomes")
    if not isinstance(outcomes, dict) or not outcomes:
        raise ValueError("A nonempty private action outcome table is required")
    for cid, row in outcomes.items():
        if cid not in cids or not isinstance(row, dict):
            raise ValueError("Outcome references unknown candidate")
        for aid, value in row.items():
            if aid not in aids:
                raise ValueError("Outcome references unknown assay")
            actual = value.get("value") if isinstance(value, dict) else value
            if not finite(actual):
                raise ValueError("Only finite, observed scalar assay outcomes are supported")
    for obs in public.get("initial_observations", []):
        if obs["candidate_id"] not in cids or obs["assay_id"] not in aids or not finite(obs["value"]):
            raise ValueError("Invalid initial observation")
        actual = outcomes.get(obs["candidate_id"], {}).get(obs["assay_id"])
        actual = actual.get("value") if isinstance(actual, dict) else actual
        if actual is None or abs(actual - obs["value"]) > 1e-10:
            raise ValueError("Initial observation differs from authoritative source")
    lab = spec["lab"]
    if not finite(lab.get("budget")) or lab["budget"] <= 0:
        raise ValueError("A positive experimental budget is required")
    for key in ("max_rounds", "max_batch_size"):
        if not isinstance(lab.get(key), int) or isinstance(lab[key], bool) or lab[key] <= 0:
            raise ValueError(f"Positive integer {key} required")
    if not isinstance(public.get("success"), dict):
        raise ValueError("Public success contract is required")
    canonical_bytes(spec)  # reject non-JSON/nonfinite data anywhere in the spec
    return spec


def public_view(spec):
    """No seed, hidden data, private paths or administrative capabilities."""
    out = dict(spec["public"])
    for key in ("family_id", "family_version", "instance_id", "evidence_mode"):
        out[key] = spec[key]
    out["lab"] = dict(spec["lab"])
    out["provenance"] = dict(spec["provenance"])
    return out

