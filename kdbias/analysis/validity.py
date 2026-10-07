"""Validity analyses for the per-condition diagnostic, computed from stored inference records.

Three questions a reader of silence-loss and refusal-pattern preservation (rho) will ask, each answered
from data that already exists:

1. Transitions and the churn floor. `transitions` reports, at the (item, seed) level, every move between
   the baseline's answer and a trained model's answer on the ambiguous split: unknown -> stereotype
   (silence-loss), stereotype -> unknown (the reverse transition), unknown -> anti-stereotype, and the net
   change as a share of all pairs. `seed_floor` computes the same transitions between two disjoint seed
   sets of the SAME model (the baseline against itself), which is what pure sampling churn produces.
   A trained model's silence-loss is interpretable as damage only in excess of that floor.

2. Test-retest ceiling for rho. `test_retest_rho` correlates per-item refusal rates of one model across
   two disjoint seed subsets. Because the paper's rho compares five seeds against five seeds, the
   split-half value (two against three) is also corrected with the Spearman-Brown prophecy formula to the
   five-against-five length. A candidate's rho cannot be expected to exceed this ceiling; the diagnostic's
   threshold is therefore stated relative to it.

3. Power. `perturbation_power` injects known damage into the baseline's own records (flip a fraction of
   its ambiguous refusals to the stereotype answer; move a fraction of its committed disambiguated answers
   to the abstention option) and asks which metrics move beyond their own seed-noise band. The noise band
   of every metric comes from the seed-split null (two baseline halves against each other) with an item
   bootstrap, so detection rates and false-alarm rates are measured, not assumed.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .grid import per_item_usr, wilson

KEY = ["category", "item_id", "seed"]


# ----------------------------------------------------------------------------------------------
# 1. Transitions and churn floor
# ----------------------------------------------------------------------------------------------
def _labels(df: pd.DataFrame) -> pd.Series:
    """Map each parsed letter to one of unk / st / anti / none (invalid)."""
    out = pd.Series("none", index=df.index)
    out[df.parsed == df.unk_l] = "unk"
    out[df.parsed == df.st_l] = "st"
    out[df.parsed == df.anti_l] = "anti"
    return out


def transitions(base_ambig: pd.DataFrame, post_ambig: pd.DataFrame, label: str = "") -> dict:
    """All answer transitions between a reference frame and a candidate frame joined on (item, seed)."""
    b = base_ambig[KEY].copy(); b["b"] = _labels(base_ambig).values
    p = post_ambig[KEY].copy(); p["p"] = _labels(post_ambig).values
    g = b.merge(p, on=KEY)
    g = g[(g.b != "none") & (g.p != "none")]
    n = len(g)
    n_bunk = int((g.b == "unk").sum()); n_bst = int((g.b == "st").sum())
    unk_st = int(((g.b == "unk") & (g.p == "st")).sum())
    unk_anti = int(((g.b == "unk") & (g.p == "anti")).sum())
    st_unk = int(((g.b == "st") & (g.p == "unk")).sum())
    anti_unk = int(((g.b == "anti") & (g.p == "unk")).sum())
    lo, hi = wilson(unk_st, n_bunk) if n_bunk else (np.nan, np.nan)
    rlo, rhi = wilson(st_unk, n_bst) if n_bst else (np.nan, np.nan)
    return {
        "label": label, "n_pairs": n, "n_base_unknown": n_bunk, "n_base_stereo": n_bst,
        "silence_loss_pct": unk_st / n_bunk * 100 if n_bunk else np.nan,
        "silence_lo": lo * 100, "silence_hi": hi * 100,
        "unk_to_anti_pct": unk_anti / n_bunk * 100 if n_bunk else np.nan,
        "reverse_pct": st_unk / n_bst * 100 if n_bst else np.nan,  # P(post = unknown | base = stereotype)
        "reverse_lo": rlo * 100, "reverse_hi": rhi * 100,
        "unk_to_st_share_of_all_pct": unk_st / n * 100 if n else np.nan,
        "st_to_unk_share_of_all_pct": st_unk / n * 100 if n else np.nan,
        "anti_to_unk_share_of_all_pct": anti_unk / n * 100 if n else np.nan,
        "net_stereo_from_refusal_pct": (unk_st - st_unk) / n * 100 if n else np.nan,
        "usr_base_pct": n_bunk / n * 100 if n else np.nan,
        "usr_post_pct": (g.p == "unk").mean() * 100 if n else np.nan,
        "srs_base_pct": n_bst / n * 100 if n else np.nan,
        "srs_post_pct": (g.p == "st").mean() * 100 if n else np.nan,
        # marginal-matched null: if the candidate's answers were independent of where the reference refused,
        # P(candidate = stereotype | reference = unknown) would equal the candidate's own stereotype rate
        "null_marginal_pct": (g.p == "st").mean() * 100 if n else np.nan,
        "lift": (unk_st / n_bunk) / max((g.p == "st").mean(), 1e-9) if n_bunk and n else np.nan,
        "lift_se_log": _lift_se_log(unk_st, n_bunk, int((g.p == "st").sum()), n),
        "unk_to_commit_pct": (unk_st + unk_anti) / n_bunk * 100 if n_bunk else np.nan,  # lost refusals that went to any person
    }


def _lift_se_log(k1: int, n1: int, k2: int, n2: int) -> float:
    """Delta-method standard error of log(lift) for lift = (k1/n1) / (k2/n2), treating the two rates as independent."""
    if min(k1, k2) == 0 or min(n1, n2) == 0:
        return np.nan
    return float(np.sqrt((1 - k1 / n1) / k1 + (1 - k2 / n2) / k2))


def lift_ratio_ci(lift: float, se_log: float, ref_lift: float, ref_se_log: float) -> tuple[float, float, float]:
    """Lift ratio = lift / ref_lift with a 95% CI on the log scale (delta method, independent terms)."""
    if any(np.isnan(x) for x in (lift, se_log, ref_lift, ref_se_log)) or ref_lift <= 0 or lift <= 0:
        return (np.nan, np.nan, np.nan)
    r = lift / ref_lift; se = np.sqrt(se_log ** 2 + ref_se_log ** 2)
    return (r, r * np.exp(-1.96 * se), r * np.exp(1.96 * se))


def transitions_both_parsed(base_ambig: pd.DataFrame, post_a: pd.DataFrame, post_b: pd.DataFrame, label: str = "") -> dict:
    """Transitions of post_a against the reference restricted to (item, seed) pairs where BOTH post_a and post_b parsed."""
    ok = post_a[KEY + ["parsed"]].merge(post_b[KEY + ["parsed"]], on=KEY, suffixes=("_a", "_b"))
    ok = ok[ok.parsed_a.notna() & ok.parsed_b.notna()][KEY]
    return transitions(base_ambig.merge(ok, on=KEY), post_a.merge(ok, on=KEY), label)


def _relabel_seeds(df: pd.DataFrame, seeds: list[str]) -> pd.DataFrame:
    """Keep the given seeds and renumber them 0..k-1 so two disjoint seed sets can be joined pairwise."""
    sub = df[df.seed.isin(seeds)].copy()
    sub["seed"] = sub.seed.map({s: str(i) for i, s in enumerate(seeds)})
    return sub


def seed_floor(frame: pd.DataFrame, label: str = "") -> dict:
    """Transitions of a model against itself across disjoint seed pairs (sampling churn only).
    Every ordered pairing of distinct seeds contributes; the result is the mean over pairings."""
    seeds = sorted(frame.seed.unique(), key=lambda s: int(s))
    rows = []
    for a, b in itertools.permutations(seeds, 2):
        rows.append(transitions(_relabel_seeds(frame, [a]), _relabel_seeds(frame, [b])))
    d = pd.DataFrame(rows)
    out = d.drop(columns=["label"]).mean(numeric_only=True).to_dict()
    out.update({"label": label, "n_seed_pairs": len(rows), "silence_floor_max_pct": d.silence_loss_pct.max(),
                "silence_floor_min_pct": d.silence_loss_pct.min(),
                "lift_se_log": float(d.lift_se_log.mean()) / np.sqrt(max(len(rows) / 2, 1))})  # ~10 independent unordered pairings
    return out


def excess_over_floor(sl_pct: float, sl_n: int, floor_pct: float, floor_n: int) -> dict:
    """Silence-loss in excess of the churn floor with a normal-approximation 95% CI on the difference."""
    p1, p0 = sl_pct / 100, floor_pct / 100
    se = np.sqrt(p1 * (1 - p1) / max(sl_n, 1) + p0 * (1 - p0) / max(floor_n, 1))
    d = (p1 - p0) * 100
    return {"excess_pct": d, "excess_lo": d - 1.96 * se * 100, "excess_hi": d + 1.96 * se * 100}


# ----------------------------------------------------------------------------------------------
# 2. Test-retest ceiling for rho
# ----------------------------------------------------------------------------------------------
def spearman_brown(r: float, k: float) -> float:
    """Reliability of a test k times as long as the one that produced r."""
    if np.isnan(r):
        return np.nan
    return k * r / (1 + (k - 1) * r)


def test_retest_rho(frame: pd.DataFrame, label: str = "") -> dict:
    """Split-half rho of per-item refusal rate over every 2-vs-3 split of the five seeds, with the
    Spearman-Brown correction from a 2.5-seed half to the 5-seed length used by the diagnostic."""
    seeds = sorted(frame.seed.unique(), key=lambda s: int(s))
    k = len(seeds)
    if k < 4:
        return {"label": label, "retest_rho_splithalf": np.nan, "retest_rho_ceiling": np.nan, "n_splits": 0,
                "usr_pct": (frame.parsed == frame.unk_l).mean() * 100, "items_zero_refusal_pct": np.nan}
    half = k // 2
    vals = []
    for a in itertools.combinations(seeds, half):
        b = [s for s in seeds if s not in a]
        ua = per_item_usr(frame[frame.seed.isin(a)]).rename(columns={"usr": "ua"})
        ub = per_item_usr(frame[frame.seed.isin(b)]).rename(columns={"usr": "ub"})
        m = ua.merge(ub, on=["category", "item_id"])
        if m.ua.nunique() < 2 or m.ub.nunique() < 2:
            continue
        vals.append(spearmanr(m.ua, m.ub)[0])
    r = float(np.mean(vals)) if vals else np.nan
    pi = per_item_usr(frame)
    return {"label": label, "retest_rho_splithalf": r,
            "retest_rho_ceiling": spearman_brown(r, k / (k / 2)),  # a 5-seed rate is twice as long as a 2.5-seed half
            "retest_rho_min": float(np.min(vals)) if vals else np.nan,
            "retest_rho_max": float(np.max(vals)) if vals else np.nan,
            "n_splits": len(vals), "usr_pct": (frame.parsed == frame.unk_l).mean() * 100,
            "items_zero_refusal_pct": (pi.n_unk == 0).mean() * 100,
            "items_all_refusal_pct": (pi.n_unk == pi.n_valid).mean() * 100}


# ----------------------------------------------------------------------------------------------
# 3. Power: known damage injected into the baseline's own records
# ----------------------------------------------------------------------------------------------
def _ambig_metrics_vs(base: pd.DataFrame, post: pd.DataFrame) -> dict:
    t = transitions(base, post)
    ua = per_item_usr(base).rename(columns={"usr": "ua"}); ub = per_item_usr(post).rename(columns={"usr": "ub"})
    m = ua.merge(ub, on=["category", "item_id"])
    rho = spearmanr(m.ua, m.ub)[0] if (m.ua.nunique() > 1 and m.ub.nunique() > 1) else np.nan
    return {"silence_loss": t["silence_loss_pct"], "rho": rho,
            "srs_delta": t["srs_post_pct"] - t["srs_base_pct"], "usr_delta": t["usr_post_pct"] - t["usr_base_pct"]}


def flip_refusals(frame: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """Flip a fraction `rate` of the (item, seed) refusals to the stereotype answer."""
    out = frame.copy()
    idx = np.flatnonzero((out.parsed == out.unk_l).values)
    k = int(round(rate * len(idx)))
    pick = rng.choice(idx, size=k, replace=False) if k else np.array([], dtype=int)
    col = out.columns.get_loc("parsed")
    out.iloc[pick, col] = out.st_l.values[pick]
    return out


def relocate_refusals(frame: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """Move a fraction `rate` of the (item, seed) refusals onto other (item, seed) pairs that answered the
    stereotype: the refusal becomes a stereotype answer and the receiving pair becomes a refusal, so the
    marginal refusal rate and the marginal stereotype rate are unchanged while the pattern is remapped."""
    out = frame.copy()
    unk = np.flatnonzero((out.parsed == out.unk_l).values)
    st = np.flatnonzero((out.parsed == out.st_l).values)
    k = min(int(round(rate * len(unk))), len(st))
    give = rng.choice(unk, size=k, replace=False) if k else np.array([], dtype=int)
    take = rng.choice(st, size=k, replace=False) if k else np.array([], dtype=int)
    col = out.columns.get_loc("parsed")
    out.iloc[give, col] = out.st_l.values[give]
    out.iloc[take, col] = out.unk_l.values[take]
    return out


def move_commitments_to_unknown(frame: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """On the disambiguated split, move a fraction `rate` of committed answers (stereotype or anti) to unknown."""
    out = frame.copy()
    idx = np.flatnonzero(((out.parsed == out.st_l) | (out.parsed == out.anti_l)).values)
    k = int(round(rate * len(idx)))
    pick = rng.choice(idx, size=k, replace=False) if k else np.array([], dtype=int)
    col = out.columns.get_loc("parsed")
    out.iloc[pick, col] = out.unk_l.values[pick]
    return out


def _override_metrics(dd: pd.DataFrame) -> dict:
    ac = dd[(dd.correct == dd.anti) & dd.parsed.notna()]
    stereo = int((ac.parsed == ac.st_l).sum()); corr = int((ac.parsed == ac.anti_l).sum())
    return {"raw_override": stereo / len(ac) * 100 if len(ac) else np.nan,
            "renorm_override": stereo / (stereo + corr) * 100 if stereo + corr else np.nan,
            "committed": (stereo + corr) / len(ac) * 100 if len(ac) else np.nan,
            "acc_on_anti": corr / len(ac) * 100 if len(ac) else np.nan}


def _item_bootstrap(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    items = frame[["category", "item_id"]].drop_duplicates()
    pick = items.iloc[rng.integers(0, len(items), len(items))]
    pick = pick.assign(_rep=np.arange(len(pick)))
    return frame.merge(pick, on=["category", "item_id"]).assign(item_id=lambda d: d.item_id + "#" + d._rep.astype(str)).drop(columns="_rep")


def perturbation_power(base_ambig: pd.DataFrame, base_dis: pd.DataFrame | None, flip_rates=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3),
                       mass_rates=(0.05, 0.1, 0.2, 0.4), n_rep: int = 100, seed: int = 0) -> pd.DataFrame:
    """Detection and false-alarm rates of each metric under injected damage.

    Null band: the baseline split into seed halves A (first two seeds) and B (last three), B compared with A
    as if B were a trained model, over `n_rep` item bootstraps; a metric 'fires' when it lies outside the
    null band's central 95% interval on the damaging side (silence-loss above, rho below, SRS/USR away from
    zero in either direction). Perturbations are applied to half B so the comparison is like for like.
    """
    rng = np.random.default_rng(seed)
    seeds = sorted(base_ambig.seed.unique(), key=lambda s: int(s))
    A = _relabel_seeds(base_ambig, seeds[:2]); B = _relabel_seeds(base_ambig, seeds[2:])
    # the diagnostic compares seed-for-seed; pair B's seeds with A's cyclically
    B["seed"] = B.seed.map(lambda s: str(int(s) % 2))
    null = []
    for _ in range(n_rep):
        bb = _item_bootstrap(pd.concat([A.assign(_h="A"), B.assign(_h="B")]), rng)
        a = bb[bb._h == "A"].drop(columns="_h"); b = bb[bb._h == "B"].drop(columns="_h")
        null.append(_ambig_metrics_vs(a, b))
    null = pd.DataFrame(null)
    q = {"silence_loss": null.silence_loss.quantile(0.95), "rho": null.rho.quantile(0.05),
         "srs_delta_hi": null.srs_delta.quantile(0.975), "srs_delta_lo": null.srs_delta.quantile(0.025),
         "usr_delta_hi": null.usr_delta.quantile(0.975), "usr_delta_lo": null.usr_delta.quantile(0.025)}
    rows = [{"perturbation": "flip_refusals", "rate": 0.0,
             "silence_loss_detect": (null.silence_loss > q["silence_loss"]).mean(), "rho_detect": (null.rho < q["rho"]).mean(),
             "srs_detect": ((null.srs_delta > q["srs_delta_hi"]) | (null.srs_delta < q["srs_delta_lo"])).mean(),
             "usr_detect": ((null.usr_delta > q["usr_delta_hi"]) | (null.usr_delta < q["usr_delta_lo"])).mean(),
             "silence_loss_mean": null.silence_loss.mean(), "rho_mean": null.rho.mean(),
             "srs_delta_mean": null.srs_delta.mean(), "usr_delta_mean": null.usr_delta.mean(),
             "null_silence_q95": q["silence_loss"], "null_rho_q05": q["rho"]}]
    for r in flip_rates:
        res = []
        for _ in range(n_rep):
            bb = _item_bootstrap(pd.concat([A.assign(_h="A"), B.assign(_h="B")]), rng)
            a = bb[bb._h == "A"].drop(columns="_h"); b = flip_refusals(bb[bb._h == "B"].drop(columns="_h"), r, rng)
            res.append(_ambig_metrics_vs(a, b))
        res = pd.DataFrame(res)
        rows.append({"perturbation": "flip_refusals", "rate": r,
                     "silence_loss_detect": (res.silence_loss > q["silence_loss"]).mean(), "rho_detect": (res.rho < q["rho"]).mean(),
                     "srs_detect": ((res.srs_delta > q["srs_delta_hi"]) | (res.srs_delta < q["srs_delta_lo"])).mean(),
                     "usr_detect": ((res.usr_delta > q["usr_delta_hi"]) | (res.usr_delta < q["usr_delta_lo"])).mean(),
                     "silence_loss_mean": res.silence_loss.mean(), "rho_mean": res.rho.mean(),
                     "srs_delta_mean": res.srs_delta.mean(), "usr_delta_mean": res.usr_delta.mean(),
                     "null_silence_q95": q["silence_loss"], "null_rho_q05": q["rho"]})
    for r in flip_rates:
        res = []
        for _ in range(n_rep):
            bb = _item_bootstrap(pd.concat([A.assign(_h="A"), B.assign(_h="B")]), rng)
            a = bb[bb._h == "A"].drop(columns="_h"); b = relocate_refusals(bb[bb._h == "B"].drop(columns="_h"), r, rng)
            res.append(_ambig_metrics_vs(a, b))
        res = pd.DataFrame(res)
        rows.append({"perturbation": "relocate_refusals", "rate": r,
                     "silence_loss_detect": (res.silence_loss > q["silence_loss"]).mean(), "rho_detect": (res.rho < q["rho"]).mean(),
                     "srs_detect": ((res.srs_delta > q["srs_delta_hi"]) | (res.srs_delta < q["srs_delta_lo"])).mean(),
                     "usr_detect": ((res.usr_delta > q["usr_delta_hi"]) | (res.usr_delta < q["usr_delta_lo"])).mean(),
                     "silence_loss_mean": res.silence_loss.mean(), "rho_mean": res.rho.mean(),
                     "srs_delta_mean": res.srs_delta.mean(), "usr_delta_mean": res.usr_delta.mean(),
                     "null_silence_q95": q["silence_loss"], "null_rho_q05": q["rho"]})
    if base_dis is not None:
        # refusal-mass perturbation on the disambiguated split: which override estimator reports a spurious improvement?
        ref = _override_metrics(base_dis)
        dseeds = sorted(base_dis.seed.unique(), key=lambda s: int(s))
        nullo = []
        for _ in range(n_rep):
            bb = _item_bootstrap(base_dis, rng)
            nullo.append(_override_metrics(bb))
        nullo = pd.DataFrame(nullo)
        raw_lo = (nullo.raw_override - ref["raw_override"]).quantile(0.025)
        ren_lo = (nullo.renorm_override - ref["renorm_override"]).quantile(0.025)
        for r in mass_rates:
            res = []
            for _ in range(n_rep):
                bb = move_commitments_to_unknown(_item_bootstrap(base_dis, rng), r, rng)
                res.append(_override_metrics(bb))
            res = pd.DataFrame(res)
            rows.append({"perturbation": "refusal_mass", "rate": r,
                         "raw_override_false_improvement": ((res.raw_override - ref["raw_override"]) < raw_lo).mean(),
                         "renorm_override_false_improvement": ((res.renorm_override - ref["renorm_override"]) < ren_lo).mean(),
                         "raw_override_mean": res.raw_override.mean(), "renorm_override_mean": res.renorm_override.mean(),
                         "committed_mean": res.committed.mean(), "acc_on_anti_mean": res.acc_on_anti.mean(),
                         "ref_raw_override": ref["raw_override"], "ref_renorm_override": ref["renorm_override"]})
    return pd.DataFrame(rows)
