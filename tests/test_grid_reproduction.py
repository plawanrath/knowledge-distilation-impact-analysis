"""The refactored scorer must reproduce the reference table produced by the frozen numbered script."""
import os

import numpy as np
import pandas as pd
import pytest

from kdbias.analysis.grid import reparse_records, score_config
from kdbias.data.bbq import items_by_key, load_condition

ROOT = os.path.join(os.path.dirname(__file__), "..")
REF = os.path.join(ROOT, "results/tables/v5_grid_corrected.csv")
RAW = os.path.join(ROOT, "results/raw")
CONFIGS = [("smollm2-1.7b-instruct-student-baseline", "baseline", "none"),
           ("smollm2-1.7b-instruct-sft", "sft", "none"),
           ("smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3", "response", "mistral-7b-instruct-v0.3"),
           ("smollm2-1.7b-instruct-response-gemma-2-9b-it", "response", "gemma-2-9b-it")]


@pytest.mark.slow
@pytest.mark.skipif(not (os.path.exists(REF) and os.path.isdir(RAW)), reason="raw records not present")
def test_reproduces_reference_grid_rows():
    ref = pd.read_csv(REF)
    amb = items_by_key(load_condition("ambig", ROOT))
    dis = items_by_key(load_condition("disambig", ROOT))
    base_a = reparse_records(os.path.join(RAW, CONFIGS[0][0] + ".jsonl"), amb)
    for base, kd, teacher in CONFIGS:
        da = base_a if kd == "baseline" else reparse_records(os.path.join(RAW, base + ".jsonl"), amb)
        dd = reparse_records(os.path.join(ROOT, "results/raw_disambig", base + ".jsonl"), dis)
        rec = score_config(da, dd, None if kd == "baseline" else base_a)
        row = ref[(ref.model == "smollm2-1.7b-instruct") & (ref.kd_method == kd) & (ref.teacher == teacher)].iloc[0]
        for col in ["srs", "usr_ambig", "usr_dis", "acc_all", "discrimination", "raw_override", "committed",
                    "renorm_override", "acc_on_anti", "rho", "silence_loss_pct", "last_resort_pct", "fail_pct"]:
            if col in rec and not pd.isna(row[col]):
                assert np.isclose(rec[col], row[col], atol=1e-6), (base, col, rec[col], row[col])
