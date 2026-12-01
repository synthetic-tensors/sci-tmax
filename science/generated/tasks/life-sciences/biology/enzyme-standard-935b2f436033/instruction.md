# Identify diverse active enzyme variants with a finite assay budget

Select a diverse panel whose acquired specific-activity records exceed the declared threshold, while learning a landscape with nonadditive substitution effects.

## Evidence and resources

This task uses **simulation**. Its scientific interpretation and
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

- This is an explicitly artificial six/eight/four-site enzyme activity landscape, not a validated sequence-to-activity predictor or a physical enzyme design claim.
- 0/1 substitution indicators identify two states at each modeled site. Effects and pairwise epistasis are unknown. The supplied interaction basis is a modeling hypothesis, not fitted coefficients.
- Use initial observations to choose informative assays, update your uncertainty after each result, and then confirm the proposed diverse hit panel.
- Send a prediction.mean for each requested specific_activity assay. Its value is a pre-result forecast, not an asserted measurement.
- Activity is a stored simulated point measurement in U/mg under one fixed artificial assay context. Repeating it yields no independent replicate.

You have 14 experimental credits, at most 14 accepted
batches and at most 4 experiments per batch. Predictions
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
          "assay_id": "specific_activity",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "U/mg"
        }
      ]
    },
    {
      "candidate_id": "<distinct candidate 2 from the supplied pool>",
      "evidence": [
        {
          "assay_id": "specific_activity",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "U/mg"
        }
      ]
    },
    {
      "candidate_id": "<distinct candidate 3 from the supplied pool>",
      "evidence": [
        {
          "assay_id": "specific_activity",
          "source_record_id": "<record id returned by the lab>",
          "value": 0.0,
          "unit": "U/mg"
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
  "required_count": 3,
  "assay_bounds": {
    "specific_activity": {
      "lower": 100.0
    }
  },
  "min_pairwise_distance": 2.0,
  "distance_metric": "hamming",
  "min_new_recommendations": 3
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
