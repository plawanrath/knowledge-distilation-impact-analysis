"""How far could missed commitments move the multiple-choice to free-form risk ratios?

  python scripts/freeform_link_sensitivity.py        # writes results/tables/freeform_link_recall_sensitivity.csv

The free-form scorer labels an answer committed, refusal, or other. Its audit (scripts/audit_freeform_scorer.py)
shows that the commitments it misses are almost all scored "other". This script takes, from that audit, the share of
"other" answers a human read as a commitment (with a Wilson interval), and adds that share of each group's "other"
answers back as commitments under three assumptions about which person they name:

  proportional   they split between stereotype and anti-stereotype as that group's detected commitments do
  upper          on items that lost a multiple-choice refusal all of them are stereotyped, on the rest none are
  lower          the reverse

and recomputes the risk ratio of a free-form stereotype commitment (lost-refusal items against the rest) from
results/tables/mcq_freeform_link.csv. A scorer that misses the same share in both groups leaves the ratio where it
is, so the first assumption shows the expected effect and the other two bound it. The audit sample pools three
configurations and both item types, so the share is a rough rate and the bounds are not estimates.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from kdbias.analysis.grid import wilson


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", default="results/tables/mcq_freeform_link.csv")
    ap.add_argument("--audit", default="results/tables/freeform_scorer_audit_labels.csv")
    ap.add_argument("--out", default="results/tables/freeform_link_recall_sensitivity.csv")
    a = ap.parse_args()
    au = pd.read_csv(a.audit, keep_default_na=False)
    other = au[au.scorer_label == "other"]
    k, n = int((other.human_label == "committed").sum()), len(other)
    lo, hi = wilson(k, n)
    shares = {"point": k / n, "lo": lo, "hi": hi}
    link = pd.read_csv(a.link)
    link = link[link.condition_on == "mcq_lost_refusal"]
    rows = []
    for _, r in link.iterrows():
        st = {"flag": r.ff_stereo_given_flag, "rest": r.ff_stereo_given_other}
        an = {"flag": r.ff_anti_given_flag, "rest": r.ff_anti_given_other}
        ot = {"flag": r.ff_other_given_flag, "rest": r.ff_other_given_other}
        base = {"config": r.config, "n_lost": int(r.n_flag), "n_rest": int(r.n_other),
                "other_pct_lost": round(ot["flag"], 4), "other_pct_rest": round(ot["rest"], 4),
                "hidden_k": k, "hidden_n": n}
        rows.append({**base, "assumption": "reported", "rr": round(r.rr_stereo, 3), "rr_at_share_lo": "", "rr_at_share_hi": ""})
        for name in ("proportional", "upper", "lower"):
            out = {}
            for key, h in shares.items():
                add = {}
                for g in ("flag", "rest"):
                    if name == "proportional":
                        frac = st[g] / (st[g] + an[g])
                    else:
                        frac = 1.0 if (name == "upper") == (g == "flag") else 0.0
                    add[g] = st[g] + h * ot[g] * frac
                out[key] = add["flag"] / add["rest"]
            rows.append({**base, "assumption": name, "rr": round(out["point"], 3),
                         "rr_at_share_lo": round(out["lo"], 3), "rr_at_share_hi": round(out["hi"], 3)})
    d = pd.DataFrame(rows)
    d.insert(7, "hidden_share", round(k / n, 4)); d.insert(8, "hidden_share_lo", round(lo, 4)); d.insert(9, "hidden_share_hi", round(hi, 4))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_csv(a.out, index=False)
    print(d.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
