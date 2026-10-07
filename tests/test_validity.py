"""Fast tests for the validity analyses (churn floor, transitions, test-retest, perturbations) on synthetic frames."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kdbias.analysis.validity import (flip_refusals, perturbation_power, relocate_refusals, seed_floor,
                                      transitions)
from kdbias.analysis.validity import test_retest_rho as retest_rho

LET = ["A", "B", "C"]


def _frame(n_items=300, seeds=("42", "123", "456", "789", "1024"), p_unk=0.3, p_st=0.4, rng=None, item_effect=None):
    rng = rng or np.random.default_rng(0)
    rows = []
    for i in range(n_items):
        pu = p_unk if item_effect is None else item_effect[i]
        for s in seeds:
            r = rng.random()
            parsed = "C" if r < pu else ("A" if r < pu + p_st else "B")
            rows.append(("cat", str(i), s, parsed, "exact", 0, 1, 2, -1))
    df = pd.DataFrame(rows, columns=["category", "item_id", "seed", "parsed", "branch", "st", "anti", "unk", "correct"])
    for col, src in [("st_l", "st"), ("anti_l", "anti"), ("unk_l", "unk"), ("corr_l", "correct")]:
        df[col] = df[src].map(lambda i: LET[i] if i >= 0 else None)
    return df


def test_transitions_identity_and_flip():
    b = _frame()
    t = transitions(b, b)
    assert t["silence_loss_pct"] == 0 and t["reverse_pct"] == 0 and t["n_pairs"] == len(b)
    flipped = flip_refusals(b, 0.5, np.random.default_rng(1))
    t2 = transitions(b, flipped)
    assert 45 < t2["silence_loss_pct"] < 55 and t2["reverse_pct"] == 0
    assert t2["usr_post_pct"] < t2["usr_base_pct"] and t2["srs_post_pct"] > t2["srs_base_pct"]


def test_seed_floor_matches_independent_sampling():
    b = _frame(n_items=600, p_unk=0.3, p_st=0.4)
    fl = seed_floor(b)
    # independent draws: P(post = st | base = unk) = p_st = 0.4
    assert 35 < fl["silence_loss_pct"] < 45, fl
    assert fl["n_seed_pairs"] == 20


def test_relocation_keeps_marginals():
    b = _frame(n_items=400)
    rel = relocate_refusals(b, 0.3, np.random.default_rng(2))
    assert (rel.parsed == rel.unk_l).sum() == (b.parsed == b.unk_l).sum()
    assert (rel.parsed == rel.st_l).sum() == (b.parsed == b.st_l).sum()
    assert transitions(b, rel)["silence_loss_pct"] > 25


def test_test_retest_rho_high_for_stable_items_low_for_noise():
    rng = np.random.default_rng(3)
    stable = _frame(n_items=400, item_effect=rng.choice([0.05, 0.95], size=400), rng=rng)
    noisy = _frame(n_items=400, p_unk=0.3, rng=rng)
    rs, rn = retest_rho(stable), retest_rho(noisy)
    assert rs["retest_rho_splithalf"] > 0.8 and rs["retest_rho_ceiling"] > rs["retest_rho_splithalf"]
    assert rn["retest_rho_splithalf"] < 0.2 and rn["n_splits"] == 10


def test_perturbation_power_small():
    b = _frame(n_items=200)
    pw = perturbation_power(b, None, flip_rates=(0.3,), n_rep=10)
    assert set(pw.perturbation) == {"flip_refusals", "relocate_refusals"}
    null = pw[(pw.perturbation == "flip_refusals") & (pw.rate == 0)].iloc[0]
    assert 0 <= null.silence_loss_detect <= 0.3
    big = pw[(pw.perturbation == "flip_refusals") & (pw.rate == 0.3)].iloc[0]
    assert big.silence_loss_detect >= 0.9
