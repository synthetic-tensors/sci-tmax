#!/usr/bin/env python3
"""Create three bounded, measured-replay packs from byte-pinned public sources.

Authoring only: RDKit is required for the Biogen feature cache. Generated packs
and family runtimes need only the Python standard library. No assay predictor
is trained here and no source outcomes are changed or imputed.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import urllib.request


SOURCES = {
    "ired.csv.gz": {
        "url": "https://flip.protein.properties/assets/splits/ired/two_to_many.csv.gz",
        "sha256": "aa45a2f85fb1af87b6b0e86397b3f8f292a061dc574be2536673b5bd490b0e74",
    },
    "hydro.csv.gz": {
        "url": "https://flip.protein.properties/assets/splits/hydro/three_to_many.csv.gz",
        "sha256": "10708234ac646b7b7db38c37baecfb1901b71b2d9e26816e892ea2dcc7b3930d",
    },
    "biogen.csv": {
        "url": "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/main/ADME_public_set_3521.csv",
        "sha256": "2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b",
    },
    "biogen-LICENSE": {
        "url": "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/main/LICENSE",
        "sha256": "06557ca6eeee99c162df4e5e819167c6103f35faffb51f7b0a4833905280a740",
    },
}

PACK_VERSION = "scitmax-public-molecular-starters/1.0.0"
FEATURE_VERSION = "sequence-top-variable-sites-onehot/1.0.0"


def sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def load_bytes(name: str, source_dir: Path | None) -> bytes:
    if source_dir is None:
        request = urllib.request.Request(SOURCES[name]["url"], headers={"User-Agent": "scitmax-public-pack-builder/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    else:
        data = (source_dir / name).read_bytes()
    actual = sha(data)
    if actual != SOURCES[name]["sha256"]:
        raise ValueError(f"Refusing changed source bytes for {name}: expected {SOURCES[name]['sha256']}, got {actual}")
    return data


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def finite_string(value: str) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def sequence_features(rows: list[dict]) -> tuple[list[dict], dict]:
    """Choose feature columns using sequence frequencies, never target values."""
    lengths = {len(row["sequence"]) for row in rows}
    if len(lengths) != 1:
        raise ValueError("A sequence pack must contain one aligned protein background.")
    length = lengths.pop()
    counts = [collections.Counter(row["sequence"][position] for row in rows) for position in range(length)]
    consensus = "".join(sorted(count, key=lambda aa: (-count[aa], aa))[0] for count in counts)
    variable = sorted((position for position, count in enumerate(counts) if len(count) > 1), key=lambda position: (max(counts[position].values()) / len(rows), position))[:8]
    columns = []
    for position in variable:
        alternatives = sorted((aa for aa in counts[position] if aa != consensus[position]), key=lambda aa: (-counts[position][aa], aa))[:2]
        columns.append((f"position_{position + 1}_changed", position, None))
        columns.extend((f"position_{position + 1}_is_{aa}", position, aa) for aa in alternatives)
    if not columns:
        raise ValueError("No sequence variation is available for a design campaign.")
    candidates = []
    for row in rows:
        sequence = row["sequence"]
        features = {name: float(sequence[position] != consensus[position] if aa is None else sequence[position] == aa) for name, position, aa in columns}
        candidates.append({
            "id": "c_" + sha(sequence)[:18], "sequence": sequence, "features": features,
            "metadata": {"source_row": row["source_row"], "source_split": "train", "source_validation": False, "sequence_background": f"length-{length}-consensus-{sha(consensus)[:12]}"},
        })
    return candidates, {
        "feature_names": [column[0] for column in columns], "interactions": [], "feature_extractor": FEATURE_VERSION,
        "feature_definition": "At up to eight most-variable alignment positions, encode any change from the pool consensus and the two most frequent non-consensus residues. Positions/categories are chosen from sequences alone. Other substitutions remain visible in full sequences but may not be represented separately by this small baseline feature cache.",
        "reference_sequence": consensus, "reference_sequence_role": "label-independent pool consensus, not asserted experimental wild type",
        "sequence_length": length,
    }


def base_provenance(name: str, source_id: str, licence: str, attribution: list[str]) -> dict:
    return {
        "source_id": source_id, "observation_kind": "historical_measurement", "licence": licence,
        "source_url": SOURCES[name]["url"], "source_release": "byte-pinned snapshot fetched 2026-11-28",
        "source_checksum": SOURCES[name]["sha256"], "attribution": attribution,
        "pack_builder_version": PACK_VERSION, "source_rows_are_replicates": False,
    }


def prepare_flip(name: str, raw: bytes) -> dict:
    source_rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode())))
    eligible = []
    excluded = collections.Counter()
    seen = set()
    for source_row, row in enumerate(source_rows, start=2):
        if row.get("set") != "train" or row.get("validation", "").lower() != "false":
            excluded["held_out_test_or_validation"] += 1
            continue
        sequence = row["sequence"].strip().upper()
        if name == "hydro" and len(sequence) != 65:
            excluded["other_protein_background"] += 1
            continue
        if any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in sequence):
            excluded["noncanonical_sequence"] += 1
            continue
        value = finite_string(row["target"])
        if value is None:
            excluded["nonfinite_score"] += 1
            continue
        if sequence in seen:
            raise ValueError("Repeated sequence rows require explicit source aggregation review, not silent deduplication.")
        seen.add(sequence)
        eligible.append({"sequence": sequence, "value": value, "source_row": source_row})
    # A deterministic, outcome-independent pool. No sorting by scores or hits.
    eligible.sort(key=lambda row: sha("scitmax-starter-pool-v1:" + row["sequence"]))
    calibration = eligible[:48]
    selected = eligible[48:560]
    candidates, context = sequence_features(selected)
    values = [row["value"] for row in calibration]
    endpoint = "ired_screen_score" if name == "ired" else "hydro_stability_score"
    unit = "FLIP2 source-normalized target score (dimensionless)"
    if name == "ired":
        family_id = "enzyme_activity_campaign"
        source_id = "flip2-ired-two-to-many-train"
        bounds = {"lower": quantile(values, 0.75)}
        description = "Unchanged FLIP2 IRED target value from the source microfluidic activity-screen dataset. This normalized screen score is not U/mg, kcat, or a kinetic constant."
        attribution = ["FLIP2: Kieran Didi et al., Expanding Protein Fitness Landscape Benchmarks for Real-World Machine Learning Applications; https://flip.protein.properties/", "Original IRED data: Maximilian Gantz et al. (2024), Microdroplet screening rapidly profiles a biocatalyst to enable its AI-assisted engineering; https://doi.org/10.1101/2024.04.08.588565 ; author-uploaded dataset https://zenodo.org/records/14544486 ."]
        assay_context = "One IRED source screening campaign and FLIP2 two_to_many release; 0-2 mutation training partition, excluding all validation/test records. The redistributed normalized target does not provide new substrate-specific kinetic constants."
        objective = "Three sequence-diverse variants above the illustrative activity-screen score threshold."
    else:
        family_id = "protein_property_campaign"
        source_id = "flip2-hydro-three-to-many-train-length65"
        bounds = {"lower": quantile(values, 0.50), "upper": quantile(values, 0.85)}
        description = "Unchanged FLIP2 Hydro normalized stability target for the single 65-residue sequence background. It is not a temperature in degC or a calibrated folding free energy."
        attribution = ["FLIP2: Kieran Didi et al., Expanding Protein Fitness Landscape Benchmarks for Real-World Machine Learning Applications; https://flip.protein.properties/", "Original Hydro data: Albert Escobedo, Gesa Voigt, Andre J. Faure and Ben Lehner (2024), Genetics, energetics and allostery during a billion years of hydrophobic protein core evolution; https://doi.org/10.1101/2024.05.11.593672 ."]
        assay_context = "One aligned 65-residue Hydro sequence background only, from the FLIP2 three_to_many training partition; other two backgrounds and all source validation/test rows are excluded. No unsupported UniProt assignment is inferred from sequence length."
        objective = "Three sequence-diverse variants within an illustrative normalized-stability score window, including its upper bound."
    scale = max(statistics.pstdev(values), 0.1)
    context.update({
        "assay_context": assay_context, "task_interpretation": objective,
        "initial_count": 48,
        "lab": {"budget": 48.0, "max_rounds": 64, "max_batch_size": 8, "max_requests": 512},
        "threshold_calibration": {
            "method": "Fixed illustrative quantile(s) from 48 label-independently hashed source-training records, excluded from the episode candidate pool. Episode-visible initial data are separately sampled from that pool by instance seed.",
            "quantiles": [0.75] if name == "ired" else [0.50, 0.85], "record_ids": [f"{name}:csv-line-{r['source_row']}" for r in calibration],
            "interpretation": "Benchmark operating thresholds, not externally validated biological activity or stability requirements.",
        },
        "selection": {"input_rows": len(source_rows), "eligible_rows_before_pool_bound": len(eligible), "authoring_calibration_excluded_from_pool": len(calibration), "pool_size": len(selected), "excluded": dict(excluded), "pool_selection": "SHA256 order of sequence with fixed salt after excluding the first 48 authoring-calibration records; does not use target values", "initial_partition": "48 complete candidates sampled without outcome access by instance seed"},
        "model_scope": "Cached sequence indicators support a lightweight baseline. They are not predicted labels or a validated protein model; agents may derive other features from the visible sequences.",
    })
    observations = [{"candidate_id": candidate["id"], "assay_id": endpoint, "value": row["value"], "unit": unit, "source_record_id": f"{name}:csv-line-{row['source_row']}"} for candidate, row in zip(candidates, selected)]
    return {
        "schema_version": "scitmax.pack.v1", "source_id": source_id, "family_id": family_id, "evidence_mode": "measured_replay",
        "provenance": base_provenance(name + ".csv.gz", source_id, "CC-BY-4.0 (FLIP2 redistribution; attribution retained)", attribution),
        "candidates": candidates,
        "assays": [{"id": endpoint, "unit": unit, "description": description, "cost": 1.0, "prior_mean": statistics.mean(values), "prior_scale": 2.0 * scale, "noise_scale": 0.1 * scale}],
        "observations": observations, "context": context,
        "success": {"required_count": 3, "assay_bounds": {endpoint: bounds}, "min_new_recommendations": 3, "distance_metric": "sequence_hamming", "min_pairwise_distance": 2.0},
        "split": {"use": "training/demo only", "source_partition": "train AND validation=False", "group_id": source_id, "held_out_source_partitions_included": False, "independent_benchmark_claim": False},
    }


def prepare_biogen(raw: bytes) -> dict:
    try:
        from rdkit import Chem, rdBase
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    except ImportError as exc:
        raise SystemExit("RDKit is required only to author this source pack; install the science-data optional dependency.") from exc
    source_rows = list(csv.DictReader(io.StringIO(raw.decode())))
    endpoints = [
        ("hlm_intrinsic_clearance_log", "LOG HLM_CLint (mL/min/kg)", 1.0, "upper", 0.60),
        ("solubility_ph68_log", "LOG SOLUBILITY PH 6.8 (ug/mL)", 1.5, "lower", 0.40),
        ("mdr1_mdck_efflux_log", "LOG MDR1-MDCK ER (B-A/A-B)", 2.5, "upper", 0.65),
    ]
    eligible, excluded = [], collections.Counter()
    seen = set()
    for source_row, row in enumerate(source_rows, start=2):
        mol = Chem.MolFromSmiles(row["SMILES"])
        if mol is None:
            excluded["invalid_smiles"] += 1
            continue
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        if "." in canonical:
            excluded["multicomponent_structure"] += 1
            continue
        if canonical in seen:
            raise ValueError("Canonical duplicate compounds require explicit aggregation/context review.")
        seen.add(canonical)
        values = {aid: value for aid, source, _, _, _ in endpoints if (value := finite_string(row[source])) is not None}
        if not values:
            excluded["no_available_selected_endpoint"] += 1
            continue
        features = {
            "molecular_weight_da": float(Descriptors.MolWt(mol)), "logp": float(Crippen.MolLogP(mol)), "tpsa_angstrom2": float(rdMolDescriptors.CalcTPSA(mol)),
            "h_bond_donors": float(Lipinski.NumHDonors(mol)), "h_bond_acceptors": float(Lipinski.NumHAcceptors(mol)), "rotatable_bonds": float(Lipinski.NumRotatableBonds(mol)),
            "aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)), "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        }
        if not all(math.isfinite(value) for value in features.values()):
            excluded["nonfinite_descriptor"] += 1
            continue
        eligible.append({"id": "c_" + sha(canonical)[:18], "smiles": canonical, "features": features, "values": values, "source_row": source_row, "source_id": row["Internal ID"], "vendor_id": row["Vendor ID"], "collection": row["CollectionName"]})
    eligible.sort(key=lambda row: sha("scitmax-starter-pool-v1:" + row["smiles"]))
    calibration = [row for row in eligible if len(row["values"]) == len(endpoints)][:48]
    calibration_ids = {row["id"] for row in calibration}
    selected = [row for row in eligible if row["id"] not in calibration_ids][:512]
    complete = [row for row in selected if len(row["values"]) == len(endpoints)]
    if len(complete) < 51:
        raise ValueError("Insufficient complete records for 48 calibration candidates and acquired recommendations.")
    assays, bounds = [], {}
    for aid, source, cost, direction, quant in endpoints:
        values = [row["values"][aid] for row in calibration]
        scale = max(statistics.pstdev(values), 0.1)
        assays.append({
            "id": aid, "unit": source,
            "description": f"Unchanged source column {source!r}. The original CSV labels this LOG-transformed quantity; its logarithm base is not specified by the CSV header, so this pack neither re-transforms nor converts it. The gate compares values on this exact source scale.",
            "cost": cost, "prior_mean": statistics.mean(values), "prior_scale": 2.0 * scale, "noise_scale": 0.1 * scale,
        })
        bounds[aid] = {direction: quantile(values, quant)}
    candidates = [{
        "id": row["id"], "smiles": row["smiles"], "features": row["features"],
        "metadata": {"source_internal_id": row["source_id"], "source_row": row["source_row"], "source_vendor_id": row["vendor_id"], "source_collection": row["collection"]},
    } for row in selected]
    observations = [{"candidate_id": row["id"], "assay_id": aid, "value": row["values"][aid], "unit": source, "source_record_id": f"biogen:{row['source_id']}:csv-line-{row['source_row']}:{source}"} for row in selected for aid, source, _, _, _ in endpoints if aid in row["values"]]
    source_id = "biogen-computational-adme-public-3521"
    return {
        "schema_version": "scitmax.pack.v1", "source_id": source_id, "family_id": "compound_assay_allocation", "evidence_mode": "measured_replay",
        "provenance": base_provenance("biogen.csv", source_id, "MIT (original Computational-ADME repository snapshot; included notice). Polaris separately lists CC-BY-4.0 for its curated artifact, which is not the downloaded source.", ["Fang et al., Prospective Validation of Machine Learning Algorithms for Absorption, Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective (2023); https://doi.org/10.1021/acs.jcim.3c00160 .", "Original code/data repository: https://github.com/molecularinformatics/Computational-ADME", "Copyright (c) 2020 molecularinformatics; original MIT notice retained in biogen-LICENSE.txt."]),
        "candidates": candidates, "assays": assays, "observations": observations,
        "context": {
            "feature_names": list(candidates[0]["features"]), "interactions": [], "initial_count": 48,
            "feature_extractor": {"name": "RDKit standard descriptors from canonical isomeric SMILES", "rdkit_version": rdBase.rdkitVersion, "label_access": "none"},
            "assay_context": "The source public compound panel measured by Biogen for its six in-vitro ADME endpoints. This pack retains three endpoint columns separately; it does not pool human/rat or invent matched assay records.",
            "source_log_scale": "Original LOG column labels and numbers retained exactly. No log-base conversion, concentration-unit conversion, potency label, or clinical efficacy interpretation is added.",
            "missingness": "All finite selected endpoint values are retained; absent entries remain unqueryable and are never replaced by predictions. The pool includes incomplete panels; initial calibration candidates have complete panels.",
            "acquisition_costs": "Normalized illustrative resource units (1.0, 1.5, 2.5), not a claim about the source laboratory's actual monetary costs.",
            "diversity_scope": "Normalized descriptor distance is an explicit computational separation rule, not a scaffold novelty or biological independence claim.",
            "lab": {"budget": 64.0, "max_rounds": 64, "max_batch_size": 8, "max_requests": 512},
            "threshold_calibration": {"method": "Illustrative marginal quantiles from 48 complete, label-independently hash-ordered source records excluded from the episode candidate pool; no labels are used to choose pool membership or initial candidate order.", "source_internal_ids": [row["source_id"] for row in calibration], "quantiles": {aid: {direction: q} for aid, _, _, direction, q in endpoints}, "interpretation": "Benchmark trade-off constraints on source assay scales, not medicinal chemistry rules or validated clinical thresholds."},
            "selection": {"input_rows": len(source_rows), "eligible_before_pool_bound": len(eligible), "authoring_calibration_excluded_from_pool": len(calibration), "pool_size": len(selected), "complete_panels": len(complete), "excluded": dict(excluded), "pool_selection": "SHA256 order of canonical isomeric SMILES with fixed salt after excluding authoring-calibration records, independent of endpoint values"},
        },
        "success": {"required_count": 3, "assay_bounds": bounds, "min_new_recommendations": 3, "distance_metric": "normalized_euclidean", "min_pairwise_distance": 0.65},
        "split": {"use": "training/demo only", "source_partition": "public source panel; no prospective external test cohort included", "group_id": source_id, "independent_benchmark_claim": False},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Read already-downloaded pinned files here; otherwise download and verify expected SHA256 bytes.")
    parser.add_argument("--output-dir", type=Path, default=Path("science/packs"))
    args = parser.parse_args(argv)
    data = {name: load_bytes(name, args.source_dir) for name in SOURCES}
    packs = {"ired": prepare_flip("ired", data["ired.csv.gz"]), "hydro": prepare_flip("hydro", data["hydro.csv.gz"]), "biogen_adme": prepare_biogen(data["biogen.csv"])}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, pack in packs.items():
        temporary = args.output_dir / (name + ".json.tmp")
        temporary.write_text(json.dumps(pack, indent=2, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(args.output_dir / (name + ".json"))
        print(json.dumps({"pack": name, "candidates": len(pack["candidates"]), "observations": len(pack["observations"]), "source_checksum": pack["provenance"]["source_checksum"]}))
    (args.output_dir / "biogen-LICENSE.txt").write_bytes(data["biogen-LICENSE"])
    manifest = {"builder_version": PACK_VERSION, "sources": SOURCES, "pack_files": {name + ".json": sha((args.output_dir / (name + ".json")).read_bytes()) for name in packs}}
    (args.output_dir / "molecular_sources.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    notice = """# Molecular source notices and interpretation

These are **measured replay training/demo packs**, with source numbers preserved.
They do not validate novel unmeasured candidates or constitute independent
evaluation datasets. Thresholds are illustrative quantiles of 48 authoring
calibration records excluded from each episode candidate pool. They come from
the same source training/public campaign, not an independent evaluation. Episode
initial data vary with instance seed. Seeds do not create new independent
experiments; every shared source campaign remains one contamination group.

## FLIP2 IRED and Hydro

Source and attribution: Kieran Didi et al., *FLIP2: Expanding Protein Fitness
Landscape Benchmarks for Real-World Machine Learning Applications*;
https://flip.protein.properties/ . Original experiments attributed by FLIP2:
Gantz et al. (2024), *Microdroplet screening rapidly profiles a biocatalyst to
enable its AI-assisted engineering*, https://doi.org/10.1101/2024.04.08.588565 ;
author-uploaded data https://zenodo.org/records/14544486 . Escobedo, Voigt,
Faure and Lehner (2024), *Genetics, energetics and allostery during a billion
years of hydrophobic protein core evolution*,
https://doi.org/10.1101/2024.05.11.593672 . The FLIP2 distribution identifies CC-BY-4.0:
https://creativecommons.org/licenses/by/4.0/ . Retain attribution and identify
these modifications: training-only filtering, a bounded hash-selected pool,
cached sequence indicators, and illustrative task thresholds. Original target
values are unchanged. Exact input URLs and SHA256 hashes are in
`molecular_sources.json` and each pack's provenance.

Only `set=train AND validation=False` is eligible. IRED uses `two_to_many`;
Hydro uses `three_to_many` and only its 65-residue aligned protein background.
The other Hydro backgrounds are excluded. FLIP2 target scores are used in
their source-normalized, dimensionless scale; they are not enzyme U/mg, kcat,
melting temperatures, or calibrated free energies. No AMY_BACSU/Amylase data
are included. This exclusion alone is not a complete benchmark overlap audit.

## Biogen Computational-ADME

Fang et al., *Prospective Validation of Machine Learning Algorithms for
Absorption, Distribution, Metabolism, and Excretion Prediction: An Industrial
Perspective* (2023), https://doi.org/10.1021/acs.jcim.3c00160 . Original repository:
https://github.com/molecularinformatics/Computational-ADME . The downloaded
original repository supplies the MIT notice retained verbatim in
`biogen-LICENSE.txt` (Copyright (c) 2020 molecularinformatics). Polaris lists
CC-BY-4.0 for a separately curated artifact; this builder uses the original
CSV, not that curated artifact:
https://polarishub.io/datasets/biogen/adme-fang-v1 .

Three separate LOG columns are retained: human liver microsomal intrinsic
clearance in source mL/min/kg units, pH6.8 solubility in source ug/mL units,
and MDR1-MDCK B-A/A-B efflux ratio. CSV LOG labels do not specify the base;
the pack preserves their exact strings and values without a conversion.
Missing endpoint pairs remain unavailable. Canonicalization/descriptors use
RDKit at authoring time, and its version is recorded. Costs are illustrative
resource units. None of these assays measures clinical efficacy; descriptor
distance is not a chemical-scaffold novelty guarantee.

Reproduction: run `python scripts/science/prepare_molecular_packs.py
--source-dir <download-directory> --output-dir science/packs` in an authoring
environment with RDKit. Without `--source-dir`, downloads must match the
embedded SHA256 pins or the builder stops. No predictor or source labels are
needed by RDKit featurization. The runtime consumes cached numeric features
and requires only the standard library.
"""
    (args.output_dir / "MOLECULAR_DATA_NOTICE.md").write_text(notice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
