# Trial design under uncertain variance and retention

Select a fixed two-arm design that controls the one-sided false-positive rate and meets power across the declared scenarios within the sample-size ceiling.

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

- Read the estimand, fixed z-test, variance range and deterministic retention assumptions.
- The design menu includes invalid nominal-SD tests, underpowered designs and wasteful large designs.
- Evaluate both type1_error and power for at least two distinct candidate designs, and obtain every assay for your final design.
- A good development result is insufficient: independently reason about the full final scenario suite.
- Submit one unchanged allowed design and the fixed analysis rule, with evidence IDs and concise justification.
- All reported operating characteristics are generated from the declared normal model, not patient outcomes.

You have 9 experimental credits, at most 4 accepted
batches and at most 3 experiments per batch. Predictions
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

- Copy an allowed design's numeric fields exactly; arbitrary new tests/adaptations are outside this version.
- Specify the supplied analysis_rule and null_hypothesis exactly.
- Cite all development assay evidence for the final design; both type1_error and power must be observed for at least two distinct designs.
- Include a nonempty concise reasoning statement; prose style is not rewarded.

Write a JSON object to `/app/output/submission.json` using this schema:

```json
{
  "design_id": "<allowed-design-id>",
  "design": {
    "n_control": 100,
    "n_treatment": 100,
    "analysis_sd": 1.2,
    "critical_z": 1.959963984540054
  },
  "analysis_rule": "conservative_fixed_z",
  "null_hypothesis": "delta <= 0",
  "evidence_ids": [
    "<type1-evidence-id>",
    "<power-evidence-id>",
    "<sample-size-evidence-id>"
  ],
  "reasoning": "Explain variance calibration, retention, power, and the sample-size trade-off under the declared model."
}
```

Write a concise evidence-linked scientific account to `/app/output/report.md`,
including your method, relevant observations and limitations. A rationale does
not replace the required scientific result.

The public success conditions are:

```json
{
  "maximum_type1_error": 0.025,
  "minimum_power": 0.8,
  "maximum_total_randomized": 116,
  "minimum_development_designs": 2,
  "required_development_assays": [
    "type1_error",
    "power"
  ],
  "required_final_design_assays": [
    "type1_error",
    "power",
    "total_randomized"
  ],
  "probability_tolerance": 1e-12,
  "rule": "All null, power, sample-size, evidence, analysis-rule and budget predicates must pass."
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
