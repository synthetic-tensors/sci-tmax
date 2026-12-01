"""Reviewed family implementations. Import lazily to keep the CLI lightweight."""
from importlib import import_module

FAMILIES = {
    "enzyme": "enzyme_activity_campaign",
    "protein": "protein_property_campaign",
    "compound": "compound_assay_allocation",
    "target": "target_evidence_to_experiment",
    "trial": "trial_design_operating_characteristics",
}


def get_family(name):
    short = name if name in FAMILIES else next(
        (k for k, v in FAMILIES.items() if v == name), None
    )
    if short is None:
        raise ValueError(f"Unknown family {name!r}; choose {', '.join(FAMILIES)}")
    return import_module(f"scitmax.families.{short}")


def names():
    return list(FAMILIES)

