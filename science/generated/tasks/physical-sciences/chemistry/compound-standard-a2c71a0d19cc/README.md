# Allocate assays to find a diverse, fully supported compound panel

Family: compound_assay_allocation 1.0.0. Evidence: measured_replay.

## Difficulty

standard tier. The task requires budgeted scientific observations,
evidence-backed decisions and a binary scientific acceptance contract.

## Reference solution

The reference uses public inputs and the same lab interface and budgets.
It receives no private outcome table. See the authoring record for provenance.

## Verification

Harbor collects the committed submission and a service-origin sealed ledger.
A separate no-network verifier checks integrity and the scientific predicates.
It writes exactly 0 or 1; continuous diagnostics are stored in metrics.json.
