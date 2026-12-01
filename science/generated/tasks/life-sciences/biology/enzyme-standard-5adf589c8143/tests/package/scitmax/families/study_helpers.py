"""Small data-only helpers shared by the target and statistical-design families."""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from typing import Any


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def evidence_id(obs: dict) -> str:
    return str(obs.get("evidence_id") or obs.get("observation_id") or obs.get("source_record_id")
               or f"{obs.get('candidate_id')}:{obs.get('assay_id')}")


def outcome_value(value: Any) -> float:
    number = value.get("value") if isinstance(value, dict) else value
    if not finite(number):
        raise ValueError("Scientific outcome must be a finite number")
    return float(number)


def observation(candidate_id: str, assay_id: str, value: float, unit: str,
                source_id: str, kind: str = "simulated") -> dict:
    return {"candidate_id": candidate_id, "assay_id": assay_id, "value": float(value),
            "unit": unit, "source_record_id": f"{source_id}:{candidate_id}:{assay_id}",
            "observation_kind": kind, "cost": 0.0}


def observed_map(public: dict, ledger: dict, spec: dict | None = None) -> tuple[dict, bool]:
    """Reconstruct evidence, rejecting fabricated or contradictory measurements."""
    found: dict[tuple[str, str], dict] = {}
    rows = public.get("initial_observations", []) + ledger.get("observations", [])
    if not isinstance(rows, list):
        return {}, False
    units = {a["id"]: a["unit"] for a in public["assays"]}
    for row in rows:
        if not isinstance(row, dict):
            return {}, False
        key = (row.get("candidate_id"), row.get("assay_id"))
        if not all(isinstance(x, str) for x in key) or not finite(row.get("value")):
            return {}, False
        if row.get("unit") != units.get(key[1]):
            return {}, False
        if spec is not None:
            expected = spec["private"]["outcomes"].get(key[0], {}).get(key[1])
            if expected is None or not math.isclose(float(row["value"]), outcome_value(expected), rel_tol=1e-10, abs_tol=1e-10):
                return {}, False
        if key in found and not math.isclose(float(found[key]["value"]), float(row["value"]), rel_tol=1e-10, abs_tol=1e-10):
            return {}, False
        found[key] = row
    return found, True


def ledger_budget_ok(spec: dict, ledger: dict) -> bool:
    used, rounds = ledger.get("budget_used"), ledger.get("rounds_used")
    return (finite(used) and 0 <= used <= spec["lab"]["budget"] + 1e-9
            and isinstance(rounds, int) and not isinstance(rounds, bool)
            and 0 <= rounds <= spec["lab"]["max_rounds"])


def availability(public: dict) -> set[tuple[str, str]]:
    if "availability" in public:
        return {(x["candidate_id"], x["assay_id"]) for x in public["availability"]}
    return {(c["id"], a["id"]) for c in public["candidates"] for a in public["assays"]}


def validate_pack(pack: dict, family_id: str) -> dict:
    if not isinstance(pack, dict) or pack.get("schema_version") != "scitmax.pack.v1":
        raise ValueError("Expected a scitmax.pack.v1 canonical source pack")
    if pack.get("family_id") != family_id:
        raise ValueError(f"Source pack family_id must be {family_id}")
    if pack.get("evidence_mode") != "measured_replay":
        raise ValueError("Measured source packs must explicitly declare measured_replay")
    if not pack.get("source_id") or not isinstance(pack.get("provenance"), dict):
        raise ValueError("Source identity and provenance are required")
    for key in ("source_url", "source_release", "licence", "source_checksum"):
        if not pack["provenance"].get(key):
            raise ValueError(f"Source provenance is missing {key}")
    candidates, assays, rows = pack.get("candidates", []), pack.get("assays", []), pack.get("observations", [])
    if not candidates or not assays or not rows:
        raise ValueError("Candidates, assay definitions and observations are required")
    ids, assay_ids = [c.get("id") for c in candidates], [a.get("id") for a in assays]
    if any(not isinstance(x, str) or not x for x in ids + assay_ids):
        raise ValueError("Candidate and assay identities must be nonempty strings")
    if len(set(ids)) != len(ids) or len(set(assay_ids)) != len(assay_ids):
        raise ValueError("Duplicate scientific identities")
    units = {}
    for assay in assays:
        if not assay.get("unit") or not finite(assay.get("cost", 1)) or assay.get("cost", 1) <= 0:
            raise ValueError("Assays require units and positive costs")
        units[assay["id"]] = assay["unit"]
    seen = set()
    for row in rows:
        pair = (row.get("candidate_id"), row.get("assay_id"))
        if pair[0] not in ids or pair[1] not in assay_ids or pair in seen:
            raise ValueError("Unknown or duplicate candidate-assay observation")
        seen.add(pair)
        if not finite(row.get("value")) or row.get("unit") != units[pair[1]]:
            raise ValueError("Invalid measurement or incompatible units")
        if row.get("relation", "=") != "=" or row.get("censoring", "exact") not in ("exact", None):
            raise ValueError("This family requires exact endpoint values; censored records need a reviewed variant")
        if not row.get("source_record_id"):
            raise ValueError("Every measured observation requires a source_record_id")
    return deepcopy(pack)


def request(candidate_id: str, assay_id: str, predicted: float) -> dict:
    return {"candidate_id": candidate_id, "assay_id": assay_id, "prediction": {"mean": float(predicted)}}


def remember(found: dict, observations: list[dict]) -> None:
    for obs in observations:
        found[(obs["candidate_id"], obs["assay_id"])] = obs


def canonical_availability(outcomes: dict) -> list[dict]:
    return [{"candidate_id": candidate, "assay_id": assay}
            for candidate in sorted(outcomes) for assay in sorted(outcomes[candidate])]
