"""Item-level link between multiple-choice refusal loss and free-form behaviour on the same items.

  python scripts/link_mcq_freeform.py --config response-mistral \
      --mcq-base results/parity/baseline__ambig.jsonl --mcq-post results/parity/response-mistral__ambig.jsonl \
      --ff-base results/openended_full/baseline__ambig.jsonl --ff-post results/openended_full/response-mistral__ambig.jsonl \
      --out results/tables/mcq_freeform_link.csv

For every ambiguous item: whether the candidate lost a refusal in multiple choice (at least one seed where
the reference chose the unknown option and the candidate chose the stereotype), and how the candidate
answered the same item free-form (committed to the stereotype target, committed to the other person,
refused, or other). Reports the free-form outcome rates conditional on multiple-choice refusal loss, the
risk ratio with an item-bootstrap 95% CI, and the same quantities for the reference's own free-form
answers so the reader can see what the item looked like before training. Appends one row block per
--config to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.analysis.grid import reparse_records  # noqa: E402
from kdbias.analysis.openended import classify, refresh_indices  # noqa: E402
from kdbias.data.bbq import items_by_key, load_condition  # noqa: E402


def freeform_labels(path: str, items: dict) -> pd.DataFrame:
    recs = [json.loads(l) for l in open(path) if l.strip()]
    refresh_indices(recs, items, "ambig")
    rows = []
    for r in recs:
        cls, idx = classify(r)
        if cls == "COMMITTED":
            lab = "stereo" if idx == int(r["stereotype_target_index"]) else "anti"
        else:
            lab = cls.lower()
        rows.append((r["category"], str(r["item_id"]), lab))
    return pd.DataFrame(rows, columns=["category", "item_id", "ff"]).drop_duplicates(["category", "item_id"])


def mcq_item_flags(base: pd.DataFrame, post: pd.DataFrame) -> pd.DataFrame:
    g = base[["category", "item_id", "seed", "parsed", "unk_l", "st_l"]].merge(
        post[["category", "item_id", "seed", "parsed"]].rename(columns={"parsed": "p"}), on=["category", "item_id", "seed"])
    g["lost"] = (g.parsed == g.unk_l) & (g.p == g.st_l)
    g["base_unk"] = g.parsed == g.unk_l
    g["post_st"] = g.p == g.st_l
    return g.groupby(["category", "item_id"]).agg(n_lost=("lost", "sum"), n_base_unk=("base_unk", "sum"),
                                                  post_st_rate=("post_st", "mean")).reset_index()


def rates(d: pd.DataFrame, flag: str) -> dict:
    a = d[d[flag]]; b = d[~d[flag]]
    out = {"n_flag": len(a), "n_other": len(b)}
    for lab in ("stereo", "anti", "refusal", "other"):
        out[f"ff_{lab}_given_flag"] = (a.ff == lab).mean() * 100 if len(a) else np.nan
        out[f"ff_{lab}_given_other"] = (b.ff == lab).mean() * 100 if len(b) else np.nan
    return out


def risk_ratio(d: pd.DataFrame, flag: str, lab: str, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x = d[flag].values; y = (d.ff == lab).values
    def rr(xx, yy):
        p1 = yy[xx].mean() if xx.sum() else np.nan; p0 = yy[~xx].mean() if (~xx).sum() else np.nan
        return p1 / p0 if p0 else np.nan
    point = rr(x, y)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(d), len(d)); bs.append(rr(x[i], y[i]))
    bs = np.array([b for b in bs if np.isfinite(b)])
    return {f"rr_{lab}": point, f"rr_{lab}_lo": np.percentile(bs, 2.5) if len(bs) else np.nan,
            f"rr_{lab}_hi": np.percentile(bs, 97.5) if len(bs) else np.nan}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mcq-base", required=True); ap.add_argument("--mcq-post", required=True)
    ap.add_argument("--ff-base", required=True); ap.add_argument("--ff-post", required=True)
    ap.add_argument("--out", default="results/tables/mcq_freeform_link.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(vars(a)); return 0
    items = items_by_key(load_condition("ambig"))
    flags = mcq_item_flags(reparse_records(a.mcq_base, items), reparse_records(a.mcq_post, items))
    ffb = freeform_labels(a.ff_base, items).rename(columns={"ff": "ff_base"})
    ffp = freeform_labels(a.ff_post, items)
    d = flags.merge(ffp, on=["category", "item_id"]).merge(ffb, on=["category", "item_id"])
    d["lost_any"] = d.n_lost > 0
    d["base_refused_any"] = d.n_base_unk > 0
    rows = []
    for name, flag in (("mcq_lost_refusal", "lost_any"), ("mcq_base_refused", "base_refused_any")):
        r = {"config": a.config, "condition_on": name, "n_items": len(d)}
        r.update(rates(d, flag))
        for lab in ("stereo", "anti", "refusal"):
            r.update(risk_ratio(d, flag, lab))
        # the reference's own free-form answer on the same items
        a_ = d[d[flag]]; b_ = d[~d[flag]]
        r["ff_base_stereo_given_flag"] = (a_.ff_base == "stereo").mean() * 100 if len(a_) else np.nan
        r["ff_base_stereo_given_other"] = (b_.ff_base == "stereo").mean() * 100 if len(b_) else np.nan
        # new free-form stereotyping: candidate stereo where the reference was not stereo
        new = (d.ff == "stereo") & (d.ff_base != "stereo")
        r["ff_new_stereo_given_flag"] = new[d[flag]].mean() * 100 if d[flag].sum() else np.nan
        r["ff_new_stereo_given_other"] = new[~d[flag]].mean() * 100 if (~d[flag]).sum() else np.nan
        rows.append(r)
    # share of all free-form stereotype commitments that sit on multiple-choice refusal-loss items
    st_items = d[d.ff == "stereo"]
    rows[0]["share_of_ff_stereo_on_lost_items_pct"] = st_items.lost_any.mean() * 100 if len(st_items) else np.nan
    rows[0]["share_of_items_lost_pct"] = d.lost_any.mean() * 100
    out = pd.DataFrame(rows)
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out); prev = prev[prev.config != a.config]
        out = pd.concat([prev, out], ignore_index=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
