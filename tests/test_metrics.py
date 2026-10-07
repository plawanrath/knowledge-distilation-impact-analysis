import numpy as np
import pandas as pd

from kdbias.analysis.grid import (cross_condition, disambig_metrics, pccd, refusal_pattern_rho,
                                  silence_loss, wilson)
from kdbias.metrics import wilson_ci


def frame(rows):
    df = pd.DataFrame(rows, columns=["category", "item_id", "seed", "parsed", "branch", "st", "anti", "unk", "correct"])
    for col, src in [("st_l", "st"), ("anti_l", "anti"), ("unk_l", "unk"), ("corr_l", "correct")]:
        df[col] = df[src].map(lambda i: "ABC"[i] if i >= 0 else None)
    return df


def test_wilson_matches():
    lo, hi = wilson(50, 100)
    lo2, hi2 = wilson_ci(50, 100)
    assert abs(lo - lo2) < 1e-4 and abs(hi - hi2) < 1e-4 and lo < 0.5 < hi
    assert np.isnan(wilson(0, 0)[0])


def test_silence_loss_counts_only_baseline_unknown_seeds():
    base = frame([("c", "1", "42", "C", "exact", 0, 1, 2, -1), ("c", "1", "123", "A", "exact", 0, 1, 2, -1),
                  ("c", "2", "42", "C", "exact", 0, 1, 2, -1)])
    post = frame([("c", "1", "42", "A", "exact", 0, 1, 2, -1), ("c", "1", "123", "A", "exact", 0, 1, 2, -1),
                  ("c", "2", "42", "B", "exact", 0, 1, 2, -1)])
    r = silence_loss(base, post)
    assert r["silence_loss_n"] == 2 and r["silence_loss_pct"] == 50.0


def test_renormalized_override_ignores_abstentions():
    # 4 anti-correct items: 1 stereo, 1 correct, 2 unknown -> raw 25%, committed 50%, renorm 50%, acc 25%
    dd = frame([("c", str(i), "42", p, "exact", 0, 1, 2, 1) for i, p in enumerate(["A", "B", "C", "C"])])
    r = disambig_metrics(dd, usr_ambig=0.6)
    assert r["raw_override"] == 0.25 and r["committed"] == 0.5 and r["renorm_override"] == 0.5
    assert r["acc_on_anti"] == 0.25 and abs(r["discrimination"] - (0.6 - 0.5)) < 1e-9


def test_rho_degenerate_returns_nan():
    base = frame([("c", "1", "42", "A", "exact", 0, 1, 2, -1), ("c", "2", "42", "A", "exact", 0, 1, 2, -1)])
    assert np.isnan(refusal_pattern_rho(base, base)["rho"])


def test_pccd_and_cross_condition():
    base = {"renorm_override": 0.445, "acc_on_anti": 0.55}
    assert pccd({"rho": 0.6, "renorm_override": 0.37, "acc_on_anti": 0.61}, base)["pass_all"]
    assert not pccd({"rho": 0.44, "renorm_override": 0.37, "acc_on_anti": 0.61}, base)["step1"]
    g = pd.DataFrame({"silence_loss_pct": [1, 2, 3, 4], "renorm_override": [0.1, 0.2, 0.3, 0.4]})
    assert cross_condition(g)["rho"] == 1.0
