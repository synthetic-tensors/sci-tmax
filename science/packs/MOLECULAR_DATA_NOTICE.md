# Molecular source notices and interpretation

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
