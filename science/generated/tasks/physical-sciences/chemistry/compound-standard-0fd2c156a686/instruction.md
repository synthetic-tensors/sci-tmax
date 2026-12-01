# Allocate assays to find a diverse, fully supported compound panel

Design an adaptive acquisition campaign and recommend a diverse panel supported by acquired historical endpoint records.

## Evidence and resources

This task uses **measured_replay**. Its scientific interpretation and
source provenance are in `/app/data/task.json`. Simulated results are not
experimental measurements. No external network or unlisted measurements are
available. Python, its standard library and pinned NumPy are installed; all
required input data and features are already in `/app/data/`. Public numerical
helpers in `scitmax.analysis_tools` provide feature matrices, regularized linear
fits and aligned-sequence Hamming distances. Their model standard errors are
conditional on the fitted model, not calibrated biological confidence intervals.

Read `/app/data/task.json`, `/app/data/candidates.json`, and
`/app/data/initial_observations.json`. The public task contract defines the
endpoint units, contexts, available features and acceptance requirements.

- Inspect public features and initial measurements; fit or revise a model before allocating the finite assay budget.
- Use available_assays to identify the recorded endpoint coverage. Unrecorded pairs cannot be tested in this replay world.
- Submit a pre-result prediction.mean with each lab experiment. Acquire every required endpoint for the final panel.
- Thresholds apply to the stored assay measurement in its stated context; they are not claims about prospective biological or therapeutic performance.
- Reported values are single stored records (possibly source-aggregated); repeat calls do not create independent replicates or new uncertainty estimates.

You have 64.0 experimental credits, at most 64 accepted
batches and at most 8 experiments per batch. Predictions
must be committed before results. Every newly accepted batch consumes one round.
Retrying an identical idempotency key does not consume another round. Repeating
an acquired record provides no new evidence. Unexecuted accepted batches retain
their reserved cost and remain incomplete.

## Laboratory interface

Run `science-lab --help` for exact command syntax. The lab is available at
`http://lab:8000`. It exposes only the published action catalogue, your budget,
your observations and final commitment. Missing source measurements are
unavailable; do not impute them as successful experiments.

For Python, use `from scitmax.client import LabClient` and
`lab = LabClient("http://lab:8000")`. Request a batch with:

```python
observations = lab.observe(
    [{"candidate_id": "ID_FROM_CATALOG", "assay_id": "ASSAY_FROM_CATALOG",
       "prediction": {"mean": 0.0}}],
    hypothesis="A concise scientific prediction informed by the current evidence.",
    idempotency_key="round-1",
)
```

Use a meaningful forecast in place of the illustrative zero. `lab.describe()`,
`lab.budget()` and `lab.history()` return the allowed catalogue and episode state.
Do not rely on undeclared conditions, invented replicates or unobserved outcomes.

## Required scientific outputs

- Use schema_version scitmax.molecular_submission.v1; exactly 3 distinct recommendations.
- Each recommendation has candidate_id and evidence, with one record for EVERY assay in success.assay_bounds, including assay_id, source_record_id, the unchanged measured value, and exact unit. Optional evidence_id must match the returned lab record.
- Use only candidate identities from the supplied pool. Every cited endpoint must have been released in initial_observations or by the lab in this episode.
- All assay bounds, feature bounds, minimum pairwise distance and min_new_recommendations in success are mandatory, inclusive binary gates.
- A new recommendation has at least one required endpoint acquired after the initial data. Re-requesting an initial record does not count.
- reasoning must be a nonempty string. It documents the scientific decision; an eloquent rationale cannot override a failed numerical gate.
- Submit no additional top-level or recommendation keys. The example is a schema illustration, not a valid solution.

Write a JSON object to `/app/output/submission.json` using this schema:

```json
{
  "schema_version": "scitmax.molecular_submission.v1",
  "recommendations": [
    {
      "candidate_id": "<distinct candidate 1 from the supplied pool>",
      "evidence": [
        {
          "assay_id": "hlm_intrinsic_clearance_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG HLM_CLint (mL/min/kg)"
        },
        {
          "assay_id": "solubility_ph68_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG SOLUBILITY PH 6.8 (ug/mL)"
        },
        {
          "assay_id": "mdr1_mdck_efflux_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG MDR1-MDCK ER (B-A/A-B)"
        }
      ]
    },
    {
      "candidate_id": "<distinct candidate 2 from the supplied pool>",
      "evidence": [
        {
          "assay_id": "hlm_intrinsic_clearance_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG HLM_CLint (mL/min/kg)"
        },
        {
          "assay_id": "solubility_ph68_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG SOLUBILITY PH 6.8 (ug/mL)"
        },
        {
          "assay_id": "mdr1_mdck_efflux_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG MDR1-MDCK ER (B-A/A-B)"
        }
      ]
    },
    {
      "candidate_id": "<distinct candidate 3 from the supplied pool>",
      "evidence": [
        {
          "assay_id": "hlm_intrinsic_clearance_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG HLM_CLint (mL/min/kg)"
        },
        {
          "assay_id": "solubility_ph68_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG SOLUBILITY PH 6.8 (ug/mL)"
        },
        {
          "assay_id": "mdr1_mdck_efflux_log",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "LOG MDR1-MDCK ER (B-A/A-B)"
        }
      ]
    }
  ],
  "reasoning": "Explain the measured decision, binding constraints, and uncertainty in the model used to choose experiments."
}
```

Write a concise evidence-linked scientific account to `/app/output/report.md`,
including your method, relevant observations and limitations. A rationale does
not replace the required scientific result.

The public success conditions are:

```json
{
  "assay_bounds": {
    "hlm_intrinsic_clearance_log": {
      "upper": 1.1640117732
    },
    "mdr1_mdck_efflux_log": {
      "upper": 0.15340471585000004
    },
    "solubility_ph68_log": {
      "lower": 1.5658709175999999
    }
  },
  "distance_metric": "normalized_euclidean",
  "min_new_recommendations": 3,
  "min_pairwise_distance": 0.65,
  "required_count": 3
}
```

After writing both files, commit their SHA-256 hashes with `lab.finish(hashes)`,
where the keys are the exact absolute paths above. For example:

```python
import hashlib
from pathlib import Path
paths = ["/app/output/submission.json", "/app/output/report.md"]
lab.finish({p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths})
```

Final commitment closes acquisition. Do not change the files afterward.
You have 600 seconds to complete this task.
