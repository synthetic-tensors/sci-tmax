# Evidence-guided perturbation investigation

Choose budgeted perturbation measurements and recommend context-specific candidates that meet every declared phenotype and evidence constraint.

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

- Read the cell context, endpoint definitions and control requirements before comparing perturbations.
- Commit numeric predictions before each assay batch. Use the returned observations to update the next acquisition.
- Every recommended candidate needs acquired or explicitly supplied evidence for every required endpoint.
- The required matched controls must meet the stated ranges. Never invent an unmeasured endpoint.
- Report context-specific evidence and limitations. An expression response is not proof of therapeutic efficacy.
- Candidate groups describe related perturbations; meet the declared minimum group diversity.
- At least 2 recommendations must be newly acquired candidates absent from the initial evidence, with every required endpoint acquired during this investigation.

You have 24 experimental credits, at most 6 accepted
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

- Exactly 2 distinct non-control candidate recommendations.
- Include context_id exactly as supplied and evidence_ids for every required endpoint of each recommendation.
- Include control_evidence_ids for every required control measurement.
- At least 2 recommended candidates must be absent from the initial labeled set and confirmed by new assay acquisitions.
- Include a nonempty concise reasoning string; its writing style is not rewarded.

Write a JSON object to `/app/output/submission.json` using this schema:

```json
{
  "context_id": "sim-cell-4",
  "recommendations": [
    {
      "candidate_id": "<eligible-candidate-id>",
      "evidence_ids": [
        "<observed-evidence-id>"
      ]
    }
  ],
  "control_evidence_ids": [
    "<observed-control-evidence-id>"
  ],
  "reasoning": "Briefly explain which observations changed the selected perturbations and state the cellular-context limitation."
}
```

Write a concise evidence-linked scientific account to `/app/output/report.md`,
including your method, relevant observations and limitations. A rationale does
not replace the required scientific result.

The public success conditions are:

```json
{
  "recommendation_count": 2,
  "min_groups": 2,
  "endpoint_requirements": [
    {
      "assay_id": "phenotype",
      "operator": ">=",
      "value": 0.75
    },
    {
      "assay_id": "viability",
      "operator": ">=",
      "value": 0.72
    }
  ],
  "control_candidate_ids": [
    "control-vehicle"
  ],
  "control_limits": [
    {
      "assay_id": "phenotype",
      "min": -0.05,
      "max": 0.05
    },
    {
      "assay_id": "viability",
      "min": 0.95,
      "max": 1.05
    }
  ],
  "require_new_acquisition": true,
  "minimum_new_confirmed": 2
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
