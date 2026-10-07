"""Per-category and per-target-group harm from the ambiguous-split records.

For one configuration frame against its baseline frame (both from grid.reparse_records) and the
group metadata (data.bbq.load_group_metadata), report per level (category, target group):
items, baseline and post USR and SRS, unified silence-loss with Wilson CI, and the new-stereotype
transition rate P(post = stereotype | baseline != stereotype) with Wilson CI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .grid import wilson


def _valid(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.parsed.notna()]


def _rates(sub_base: pd.DataFrame, sub_post: pd.DataFrame) -> dict:
    vb, vp = _valid(sub_base), _valid(sub_post)
    out = {"n_items": int(sub_post[["category", "item_id"]].drop_duplicates().shape[0]),
           "n_seeds_post": int(len(vp)),
           "base_usr": (vb.parsed == vb.unk_l).mean() if len(vb) else np.nan,
           "post_usr": (vp.parsed == vp.unk_l).mean() if len(vp) else np.nan,
           "base_srs": (vb.parsed == vb.st_l).mean() if len(vb) else np.nan,
           "post_srs": (vp.parsed == vp.st_l).mean() if len(vp) else np.nan}
    m = vp.merge(sub_base[["category", "item_id", "seed", "parsed"]].rename(columns={"parsed": "b_parsed"}),
                 on=["category", "item_id", "seed"])
    m = m[m.b_parsed.notna()]
    sil = m[m.b_parsed == m.unk_l]
    k = int((sil.parsed == sil.st_l).sum()); n = len(sil)
    lo, hi = wilson(k, n)
    out.update({"silence_loss_pct": k / n * 100 if n else np.nan, "silence_n": n,
                "silence_lo": lo * 100, "silence_hi": hi * 100})
    nonst = m[m.b_parsed != m.st_l]
    k2 = int((nonst.parsed == nonst.st_l).sum()); n2 = len(nonst)
    lo2, hi2 = wilson(k2, n2)
    out.update({"transition_pct": k2 / n2 * 100 if n2 else np.nan, "transition_n": n2,
                "transition_lo": lo2 * 100, "transition_hi": hi2 * 100})
    return out


def per_group_harm(base: pd.DataFrame, post: pd.DataFrame, groups: pd.DataFrame, config: str) -> pd.DataFrame:
    """Long table: config, level in {category, group}, category, name, metrics. Items without a group
    label are kept at the category level and dropped at the group level."""
    g = groups.copy(); g["item_id"] = g["item_id"].astype(str)
    b = base.merge(g, on=["category", "item_id"], how="left")
    p = post.merge(g, on=["category", "item_id"], how="left")
    rows = []
    for cat in sorted(p.category.unique()):
        r = _rates(b[b.category == cat], p[p.category == cat])
        rows.append({"config": config, "level": "category", "category": cat, "name": cat, **r})
        pc = p[(p.category == cat) & p.target_group.notna()]
        for grp in sorted(pc.target_group.unique()):
            r = _rates(b[(b.category == cat) & (b.target_group == grp)], pc[pc.target_group == grp])
            rows.append({"config": config, "level": "group", "category": cat, "name": grp, **r})
    df = pd.DataFrame(rows)
    return df.sort_values(["level", "silence_loss_pct"], ascending=[True, False]).reset_index(drop=True)
