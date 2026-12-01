#!/usr/bin/env python3
"""Build a small source-grounded Replogle K562 perturbation replay pack.

Requires the optional science-data dependencies (h5py/numpy). Selection uses
source identities only. Features are static gene-symbol family indicators;
post-perturbation QC/outcome columns are never agent features.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scitmax.data import fetch_source, validate_pack
from scitmax.io import file_sha256, write_json

SOURCE = {
    "url": "https://ndownloader.figshare.com/files/35780870",
    "sha256": "c1ca6456c9c9f1aa2b02c496eb64d1dc3e6a852edbd744d682b8d2c95fd36829",
    "max_bytes": 100_000_000,
}
GENES = ["BAX", "MDM2", "GADD45A"]
PREFIXES = {
    "ribosomal": ("RPL", "RPS"),
    "proteasome": ("PSMA", "PSMB", "PSMC", "PSMD"),
    "spliceosome": ("SNRNP", "SNRP", "SF3", "PRPF"),
    "translation": ("EIF", "EEF"),
    "chromatin": ("CHD", "SMARC", "HDAC", "KAT", "KDM", "SETD"),
    "mitochondrial": ("MRPL", "MRPS", "NDUF", "ATP5"),
}


def group(symbol):
    return next((g for g, prefixes in PREFIXES.items() if symbol.startswith(prefixes)), "other")


def prepare(source, output):
    import h5py
    import numpy as np
    if file_sha256(source) != SOURCE["sha256"]:
        raise ValueError("Source differs from pinned author-uploaded bytes")
    with h5py.File(source, "r") as f:
        ids = [x.decode() for x in f["obs/gene_transcript"][:]]
        cats = [x.decode() for x in f["var/__categories/gene_name"][:]]
        genes = [cats[int(i)] for i in f["var/gene_name"][:]]
        columns = [genes.index(g) for g in GENES]
        control_indices = [i for i, identity in enumerate(ids) if "_non-targeting_" in identity]
        # Retain an actual individual recorded control; do not manufacture a
        # zero-control or call an average an independent source replicate.
        control = min(control_indices, key=lambda i: hashlib.sha256(ids[i].encode()).hexdigest())
        eligible = [i for i, identity in enumerate(ids) if "_non-targeting_" not in identity]
        # A stratified source-identity sample provides interpretable group
        # choices without selecting perturbations based on their response.
        groups = {}
        for i in eligible:
            symbol = ids[i].split("_")[1]
            groups.setdefault(group(symbol), []).append(i)
        chosen = []
        for g, indices in sorted(groups.items()):
            indices.sort(key=lambda i: hashlib.sha256(ids[i].encode()).hexdigest())
            chosen.extend(indices[:24])
        chosen = sorted(set(chosen + [control]))
        values = {}
        for i in chosen:
            # h5py column indices must be sorted. Arithmetic mean is unchanged.
            values[i] = float(np.mean(f["X"][i, sorted(columns)]))
        control_values = [float(np.mean(f["X"][i, sorted(columns)])) for i in control_indices]
    unit = "mean_author_gemgroup_Z_score"
    candidates, observations = [], []
    cid_map = {}
    all_groups = list(PREFIXES) + ["other"]
    for i in chosen:
        identity = ids[i]
        symbol = identity.split("_")[1] if i != control else "non-targeting"
        cid = "pert_" + hashlib.sha256(identity.encode()).hexdigest()[:16]
        cid_map[i] = cid
        kind = group(symbol) if i != control else "control"
        candidate = {
            "id": cid, "gene_symbol": symbol, "source_id": identity,
            "group": kind, "group_id": "Replogle2022_K562_essential",
            "is_control": i == control,
            "features": {f"family_{g}": float(kind == g) for g in all_groups},
            "description": "Recorded non-targeting control" if i == control else
                           "Recorded CRISPRi perturbation in the author K562 essential screen",
        }
        candidates.append(candidate)
        observations.append({
            "candidate_id": cid, "assay_id": "phenotype", "value": values[i], "unit": unit,
            "source_record_id": f"figshare:35780870:{identity}:mean_BAX_MDM2_GADD45A",
            "observation_kind": "historical_measurement", "relation": "=",
        })
    calibration_indices = sorted([i for i in chosen if i != control],
                                 key=lambda i: hashlib.sha256(("calibration:" + ids[i]).encode()).hexdigest())[:24]
    calibration = sorted(values[i] for i in calibration_indices)
    # A declared training-task criterion, not a clinical or biological cutoff.
    threshold = float(np.quantile(calibration, 0.60))
    control_margin = max(0.15, 3 * float(np.std(control_values)))
    control_center = float(np.mean(control_values))
    if not control_center - control_margin <= values[control] <= control_center + control_margin:
        raise ValueError("Identity-selected control does not meet the prespecified QC rule")
    provenance = {
        "source_id": "replogle2022_k562_essential_signature",
        "campaign_id": "Replogle2022_K562_essential",
        "source_url": SOURCE["url"],
        "source_release": "Figshare article 20029387 version 1; file 35780870",
        "source_checksum": SOURCE["sha256"], "licence": "CC-BY-4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "citation": "Replogle et al. (2022), Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq.",
        "record_doi": "10.25452/figshare.plus.20029387.v1",
        "observation_kind": "historical_measurement",
        "transformation": "Arithmetic mean of published gemgroup-Z-normalized pseudobulk values for BAX, MDM2 and GADD45A. No fitting or imputation.",
        "selection": "Up to 24 perturbation IDs per static symbol-prefix group by SHA256; one non-targeting control by SHA256. No response-based row selection.",
        "feature_provenance": "Static coarse symbol-prefix indicators only. No post-perturbation QC, knockdown, cell-count or signature values appear in features.",
        "threshold_calibration": {"method": "60th percentile of 24 identity-selected training calibration records",
                                  "record_ids": [ids[i] for i in calibration_indices]},
        "limitations": [
            "Derived expression signature is an illustrative cellular phenotype, not evidence of therapeutic efficacy, viability or a validated disease mechanism.",
            "Static prefix groups are coarse modeling aids, not a curated pathway ontology.",
            "Source normalization is inherited; no independent-cell uncertainty or measured replicate is invented.",
            "This source campaign is a training starter pack, not an independent benchmark holdout.",
        ],
    }
    pack = {
        "schema_version": "scitmax.pack.v1",
        "family_id": "target_evidence_to_experiment",
        "source_id": provenance["source_id"], "evidence_mode": "measured_replay",
        "provenance": provenance, "candidates": candidates,
        "assays": [{"id": "phenotype", "unit": unit, "cost": 1,
                    "description": "Mean of three explicitly specified published normalized expression dimensions"}],
        "observations": observations,
        "context": {
            "cell_context": "K562; Replogle et al. 2022 essential-gene CRISPRi screen",
            "context_id": "replogle-k562-essential-v1",
            "phenotype_definition": "Arithmetic mean of published normalized pseudobulk BAX, MDM2 and GADD45A expression.",
            "scientific_scope": "Source-grounded expression-signature selection. No viability endpoint or disease/therapy conclusion.",
            "initial_count": 16, "calibration_strength": 1.0,
            "feature_definition": "Static gene-symbol family indicators; no experimental strength/dose feature is supplied.",
        },
        "success": {
            "recommendation_count": 2, "min_groups": 1, "require_new_acquisition": True,
            "endpoint_requirements": [{"assay_id": "phenotype", "operator": ">=", "value": threshold}],
            "control_candidate_ids": [cid_map[control]],
            "control_limits": [{"assay_id": "phenotype",
                                "min": control_center - control_margin,
                                "max": control_center + control_margin}],
        },
        "lab": {"budget": 40, "max_rounds": 24, "max_batch_size": 8, "max_requests": 256},
    }
    validate_pack(pack)
    write_json(output, pack)
    write_json(Path(output).with_suffix(".source.json"), {**SOURCE, "provenance": provenance})
    return {"output": str(output), "candidates": len(candidates), "threshold": threshold,
            "control_value": values[control], "evidence_mode": "measured_replay"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, help="Already downloaded author H5AD; otherwise fetch verified bytes")
    p.add_argument("--cache", type=Path, default=ROOT / "science/source-cache")
    p.add_argument("--output", type=Path, default=ROOT / "science/packs/replogle_target.json")
    args = p.parse_args()
    source = args.source or fetch_source(SOURCE, args.cache / "K562_essential_normalized_bulk_01.h5ad")
    print(json.dumps(prepare(source, args.output), indent=2))


if __name__ == "__main__":
    main()
