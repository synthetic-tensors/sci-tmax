# Scientific source packs

All included measured values derive from public sources. A measured source is
not interchangeable with a simulator, a prediction, a clinical outcome or an
independent experiment. Each pack contains original source identifiers,
checksum, units, transformation, licence and campaign grouping.

| Pack | Source | Bundled slice | Main restriction |
| --- | --- | --- | --- |
| `ired.json` | [FLIP2 IRED two-to-many](https://flip.protein.properties/assets/splits/ired/two_to_many.csv.gz) | 512 candidates, source activity scores | Only original training rows; validation/test excluded; not kcat |
| `hydro.json` | [FLIP2 Hydro three-to-many](https://flip.protein.properties/assets/splits/hydro/three_to_many.csv.gz) | 512 aligned variants from the single 65-residue background, source stability scores | Other backgrounds and validation/test rows excluded; source-normalized scale |
| `biogen_adme.json` | [Biogen Computational-ADME](https://github.com/molecularinformatics/Computational-ADME) | 512 molecules; 1,143 available records on three endpoints | Preserve exact source LOG values and missingness; no potency or clinical-safety inference |
| `replogle_target.json` | [Replogle author-uploaded data v1](https://doi.org/10.25452/figshare.plus.20029387.v1) | 160 perturbations/controls and a declared expression summary | K562 context; no invented viability or therapeutic-efficacy endpoint |

Read `science/packs/MOLECULAR_DATA_NOTICE.md`,
`science/packs/molecular_sources.json`, the Biogen licence and each pack's
`provenance` before redistribution. FLIP2 redistribution is documented as
CC BY 4.0 with source attribution; the selected Biogen original source has its
own bundled MIT notice; Replogle's selected author record states CC BY 4.0.

## Constructing measured instances

Candidate sampling uses sequence/chemical/source identifiers independently of
outcome values. Missing endpoint pairs never become zeros. Each molecular pack
uses 48 separate authoring-calibration records from its eligible training/public
source panel to set illustrative quantile thresholds; those records are
excluded from the 512-candidate episode pool. Each instance seed selects a
different initial set of 48 complete candidates from that pool. It changes
visible evidence without resampling the underlying experiment. The separate
calibration rows remain part of the same source campaign, not an independent
validation study.

Sequence features are calculated from public sequences; chemical descriptors
are cached offline using the recorded RDKit version. These do not use outcome
labels. The reference sees only the per-instance public views and subsequently
acquired measurements.

IRED and Hydro use the unchanged, dimensionless FLIP2 target scores. These
are not catalytic constants, enzyme-specific activities in U/mg, melting
temperatures or calibrated free energies. The Hydro task's two-sided score
window is an illustrative selection objective, not a universal desirable
stability range. Its diversity rule counts mismatched positions in aligned
sequences.

The Biogen pack retains the separate source columns `LOG HLM_CLint (mL/min/kg)`,
`LOG SOLUBILITY PH 6.8 (ug/mL)` and `LOG MDR1-MDCK ER (B-A/A-B)`. The CSV header
does not specify the logarithm base; the importer preserves the exact LOG
values and unit strings without converting them. Of the 512 candidates, 218
have all three endpoints; the remaining missing pairs are unavailable.
Assay costs are illustrative resource units, not reported laboratory prices.
Descriptor distance is a computational separation rule, not scaffold novelty.

Assay fields such as `prior_mean`, `prior_scale` and `noise_scale` configure the
reference model using the authoring-calibration data. They do not report assay
replicate precision or experimentally validated uncertainty. The public
`scitmax.analysis_tools` module provides NumPy feature matrices, SVD ridge fits
and aligned-sequence Hamming distances. Its conditional linear-model standard
errors are also not calibrated biological confidence intervals.

The Replogle pack averages the published normalized BAX, MDM2 and GADD45A
expression dimensions. This is an explicit derived cellular phenotype.
Static gene-symbol prefix groups are coarse modeling aids, not a curated
pathway ontology. A real non-targeting record is retained as a required control.
Post-perturbation cell counts, knockdown summaries and outcome statistics are
not public predictive features.

The Replogle starter has one measured endpoint. Its threshold is an
illustrative 60th-percentile criterion calibrated on 24 identity-selected
records within the same training candidate pool. Those calibration records
are listed in provenance and are not an independent holdout. This is not a
clinical or mechanistic decision threshold. Each seed exposes 16 non-control
candidates as initial evidence, chosen by identity without consulting their
outcomes. Success requires two newly confirmed candidates absent from that
initial labeled set, together with the matched-control evidence. Re-requesting
an initial hit does not make it a new confirmation. No dose, viability,
independent-cell uncertainty or additional experimental replicate is inferred
from the pseudobulk summary.

These sources are starter **training** campaigns. Repeated source subsets do
not create independent campaigns. Reports must distinguish instance count,
source campaign count and trial count. The generated manifest labels measured
examples as within-campaign replay; a held-out seed alone does not justify a
new-protein, new-series or new-study transfer claim.

## Generic CSV metadata

`scitmax ingest` takes a source CSV and a JSON metadata file. For example:

```json
{
  "family_id": "enzyme",
  "partition": "train",
  "campaign_id": "your-independent-experiment-id",
  "provenance": {
    "source_id": "your-reviewed-campaign",
    "campaign_id": "your-independent-experiment-id",
    "source_url": "https://your-source.example/data",
    "source_release": "immutable-release",
    "licence": "the-actual-data-licence",
    "source_checksum": "replace-with-actual-source-sha256"
  },
  "columns": {
    "id": "record_id",
    "sequence": "sequence",
    "partition": "set",
    "validation": "validation",
    "features": {"descriptor": "cached_descriptor"},
    "assays": [
      {"id": "activity", "column": "measured_activity", "unit": "source_units", "cost": 1}
    ]
  },
  "context": {"initial_count": 16},
  "success": {
    "required_count": 3,
    "assay_bounds": {"activity": {"lower": 1.0}},
    "distance_metric": "sequence_hamming",
    "min_pairwise_distance": 2,
    "min_new_recommendations": 3
  }
}
```

Replace the illustrative threshold and units with a reviewed contract. This
example assumes equal-length, aligned sequences for its Hamming-distance rule;
other entity types need an appropriate explicit distance metric. The top-level
`campaign_id` supplies the default candidate grouping, while the provenance
entry retains the source attribution. This example is not a dataset or a
source of scientific ground truth.

The generic importer rejects duplicate declared sequence/SMILES/record
identities and repeated candidate-assay pairs. Invalid numerical measurements,
mismatched units and censored values represented as exact observations are
rejected; declared missing markers remain unavailable.
Review genuine replicate structure or a censored-data family explicitly rather
than averaging or coercing it silently. CSV import supports explicit feature
columns and basic sequence features; raw SMILES imports require supplied
cached features. The generic importer hashes the supplied identity strings; it
does not recognize different SMILES strings for the same chemical structure.
Canonicalize chemical identities with a reviewed adapter before importing.
The Biogen preparation script canonicalizes isomeric SMILES with RDKit,
excludes multicomponent structures, rejects duplicate canonical identities and
computes its descriptor cache.

## Clinical tasks

The trial family uses a fixed, one-sided two-arm z-test for a continuous mean
difference. Outcomes are independent normal variables with equal true SD in
both arms, bounded by the supplied variance envelope. The analysis SD is fixed
before outcomes; retained arm sizes are `floor(n_randomized * (1 - dropout))`.
This is deterministic retention, not simulated random dropout or an assumption
that the true variance is estimated without error from a patient cohort.

The agent chooses an unchanged candidate from a bounded design menu and
obtains both type-I error and power evidence for at least two development
designs. All three development assays are required for the final design.
The verifier then independently recalculates null rejection probability and
power across the declared final scenario suite, and enforces the randomized
sample-size ceiling. Simply choosing the largest candidate fails that ceiling.
The probabilities come from the standard normal CDF, so there is no Monte Carlo
precision claim or reconstruction of patient-level outcomes. Passing these
finite, explicit model checks does not establish real clinical adequacy.

Clinical registry records can supply separately attributed context in a future
pack. They cannot be imported as measured counterfactual power/error results;
the implementation rejects that misuse.

## Private and prospective data

A local private pack uses the same canonical schema and visibility boundaries.
No upload occurs during generation. Deployment must choose appropriate storage,
retention and model-provider routing.

The current sidecar serves finite replay or precomputed simulator outcomes.
Physical lab dispatch requires a separately implemented backend with
authorization, sample/protocol provenance, asynchronous work orders and
quality-controlled ingestion. A replay credential does not grant physical
experiment execution.

