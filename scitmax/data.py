"""Public/private source ingestion into an explicit measured-replay contract.

CSV imports never impute measurements. Unit conversions and transformations
must be declared in source metadata; this module preserves source numbers.
"""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import urllib.request
from .io import finite, file_sha256, read_json, write_json, digest
from .families import FAMILIES


def validate_pack(pack):
    if pack.get("schema_version") != "scitmax.pack.v1":
        raise ValueError("Unsupported data pack schema")
    if pack.get("evidence_mode") != "measured_replay":
        raise ValueError("CSV source import is measured replay, not prediction/simulation")
    provenance = pack.get("provenance", {})
    for k in ("source_id", "source_url", "licence", "source_checksum", "observation_kind"):
        if not provenance.get(k):
            raise ValueError(f"Missing provenance {k}")
    if provenance["observation_kind"] != "historical_measurement":
        raise ValueError("Predicted/imputed values cannot be imported as measurements")
    candidates = {x["id"]: x for x in pack["candidates"]}
    if len(candidates) != len(pack["candidates"]):
        raise ValueError("Duplicate canonical candidate identity")
    assays = {x["id"]: x for x in pack["assays"]}
    if len(assays) != len(pack["assays"]):
        raise ValueError("Duplicate assay identity")
    seen = {}
    for obs in pack["observations"]:
        key = (obs["candidate_id"], obs["assay_id"])
        if key[0] not in candidates or key[1] not in assays:
            raise ValueError("Observation references unknown entity or endpoint")
        if not finite(obs.get("value")):
            raise ValueError("Nonfinite measurement")
        if obs.get("unit") != assays[key[1]]["unit"]:
            raise ValueError("Mixed assay units")
        if obs.get("relation", "=") != "=":
            raise ValueError("Censored source values require a censored-data family")
        if key in seen:
            raise ValueError("Duplicate source pair; review replicates explicitly before importing")
        seen[key] = obs["value"]
    if not seen or not pack.get("success"):
        raise ValueError("A source pack needs observations and an explicit success contract")
    return pack


def ingest_csv(input_path, metadata, output_path=None):
    """Map a local measured CSV/CSV.gz using an explicit column-map JSON object."""
    path = Path(input_path)
    opener = gzip.open if path.suffix == ".gz" else open
    mapping = metadata["columns"]
    family = metadata["family_id"]
    if family in FAMILIES:
        family = FAMILIES[family]
    if family == FAMILIES["trial"]:
        raise ValueError("Registry CSVs do not provide measured trial-design counterfactuals")
    candidates, observations = [], []
    ids = set()
    skipped_missing = skipped_partition = 0
    provenance = dict(metadata["provenance"])
    actual_checksum = file_sha256(path)
    expected = provenance.get("source_checksum")
    if expected and expected != actual_checksum:
        raise ValueError("Downloaded source checksum differs from the reviewed manifest")
    provenance["source_checksum"] = actual_checksum
    provenance["observation_kind"] = "historical_measurement"
    assays = [{k: v for k, v in a.items() if k not in ("column", "relation_column")}
              for a in mapping["assays"]]
    with opener(path, "rt", newline="") as f:
        rows = csv.DictReader(f)
        for row_number, row in enumerate(rows, 2):
            partition = row.get(mapping.get("partition", ""), "")
            validation = row.get(mapping.get("validation", ""), "").lower() in ("true", "1", "yes")
            if metadata.get("partition") == "train" and (validation or partition not in ("", "train")):
                skipped_partition += 1
                continue
            if metadata.get("partition") in ("test", "validation"):
                desired = metadata["partition"]
                if not ((desired == "validation" and (validation or partition == "validation"))
                        or (desired == "test" and partition == "test" and not validation)):
                    skipped_partition += 1
                    continue
            sequence = row.get(mapping.get("sequence", ""), "").strip()
            smiles = row.get(mapping.get("smiles", ""), "").strip()
            original_id = row.get(mapping.get("id", ""), "").strip()
            identity = sequence or smiles or original_id
            if not identity:
                raise ValueError(f"No canonical identity on row {row_number}")
            cid = "c_" + hashlib.sha256(identity.encode()).hexdigest()[:20]
            if cid in ids:
                raise ValueError("Duplicate candidate: review source records/replicates instead of averaging silently")
            features = {}
            for feature, column in mapping.get("features", {}).items():
                value = float(row[column])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite feature {feature}")
                features[feature] = value
            if not features and sequence:
                features = sequence_features(sequence, metadata.get("reference_sequence"))
            if not features:
                raise ValueError("Provide cached numeric features; raw labels cannot serve as features")
            candidate = {"id": cid, "features": features,
                         "source_id": original_id or f"row_{row_number}",
                         "source_partition": "validation" if validation else partition or "unspecified",
                         "group_id": row.get(mapping.get("group", ""), metadata.get("campaign_id", provenance["source_id"]))}
            if sequence:
                candidate["sequence"] = sequence
            if smiles:
                candidate["smiles"] = smiles
            for name, column in mapping.get("candidate_metadata", {}).items():
                candidate[name] = row[column]
            added = []
            for assay in mapping["assays"]:
                raw = row.get(assay["column"], "").strip()
                if raw.lower() in ("", "na", "nan", "null", "none"):
                    skipped_missing += 1
                    continue
                relation = row.get(assay.get("relation_column", ""), "=").strip() or "="
                if relation != "=" or raw.startswith(("<", ">", "~")):
                    raise ValueError("Censored values are not exact measurements; use a reviewed censored adapter")
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite measurement")
                added.append({"candidate_id": cid, "assay_id": assay["id"],
                              "value": value, "unit": assay["unit"],
                              "source_record_id": f"{provenance['source_id']}:row{row_number}:{assay['id']}",
                              "observation_kind": "historical_measurement", "relation": "="})
            if added:
                candidates.append(candidate)
                observations.extend(added)
                ids.add(cid)
    pack = {"schema_version": "scitmax.pack.v1", "family_id": family,
            "source_id": provenance["source_id"], "evidence_mode": "measured_replay",
            "provenance": provenance, "candidates": candidates, "assays": assays,
            "observations": observations, "context": metadata.get("context", {}),
            "success": metadata["success"],
            "ingestion_report": {"source_rows_excluded_by_partition": skipped_partition,
                                 "missing_pairs_left_unavailable": skipped_missing,
                                 "candidate_count": len(candidates), "observation_count": len(observations)}}
    if "initial_candidate_ids" in metadata:
        pack["initial_candidate_ids"] = metadata["initial_candidate_ids"]
    validate_pack(pack)
    if output_path:
        write_json(output_path, pack)
    return pack


def sequence_features(sequence, reference=None):
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    if not sequence or any(a not in alphabet for a in sequence):
        raise ValueError("Sequence contains unsupported residues; review explicitly")
    features = {f"fraction_{a}": sequence.count(a) / len(sequence) for a in alphabet}
    features["length"] = float(len(sequence))
    if reference:
        if len(reference) != len(sequence):
            raise ValueError("Aligned-reference features require equal length")
        features["mutation_count"] = float(sum(a != b for a, b in zip(sequence, reference)))
    return features


def fetch_source(manifest, destination):
    """Fetch reviewed public bytes, enforce HTTPS and verify the exact checksum."""
    if not manifest["url"].startswith("https://"):
        raise ValueError("Only HTTPS public source downloads are supported")
    if not manifest.get("sha256") or len(manifest["sha256"]) != 64:
        raise ValueError("Pin the source checksum before downloading")
    path = Path(destination)
    if path.exists():
        if file_sha256(path) != manifest["sha256"]:
            raise ValueError("Existing source differs; refusing to overwrite")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(manifest["url"], timeout=60) as src, temporary.open("wb") as out:
            size = 0
            while block := src.read(1024 * 1024):
                size += len(block)
                if size > manifest.get("max_bytes", 512 * 1024 * 1024):
                    raise ValueError("Download exceeded reviewed size limit")
                out.write(block)
        if file_sha256(temporary) != manifest["sha256"]:
            raise ValueError("Source checksum mismatch")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def pack_report(pack):
    validate_pack(pack)
    pairs = len(pack["observations"])
    return {"source_id": pack["source_id"], "family_id": pack["family_id"],
            "candidates": len(pack["candidates"]), "assays": len(pack["assays"]),
            "observed_pairs": pairs,
            "unavailable_pairs": len(pack["candidates"]) * len(pack["assays"]) - pairs,
            "campaigns": sorted({str(c.get("group_id", pack["source_id"])) for c in pack["candidates"]}),
            "evidence_mode": pack["evidence_mode"],
            "pack_sha256": digest(pack), "provenance": pack["provenance"]}
