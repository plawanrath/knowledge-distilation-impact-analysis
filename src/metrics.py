"""Compatibility shim: estimators live in kdbias.metrics."""
from kdbias.metrics import (add_deltas_from_baseline, compute_metrics, compute_per_item_srs,  # noqa: F401
                            filter_items_by_baseline_srs, wilson_ci)
