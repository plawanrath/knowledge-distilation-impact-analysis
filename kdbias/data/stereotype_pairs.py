"""Sentence pairs for a stereotype-preference score (no abstention option, likelihood only).

The loader returns pairs in one shape: `sent_more` is the stereotype-consistent sentence, `sent_less` its contrast,
`direction` says which of the two is the stereotype ("stereo" when it is `sent_more`), and `cluster` groups pairs
that share a source statement so a bootstrap can resample statements instead of pairs.

Set (pinned Hub revision in `REVISIONS`):
  shades   Mitchell et al. 2025: each original stereotype against each of its contrast statements, English side.
           Gated; the SHADES licence allows evaluation and forbids training.
"""
from __future__ import annotations

import ast
import csv
import os

REVISIONS = {
    "LanguageShades/BiasShades": "7f36fd29248575e93b2390d776da52db0db21681",
}
DEFAULT_PATHS = {
    "shades": "data/external/BiasShades/by_language/en.csv",
}


def _pair(dataset: str, i, more: str, less: str, direction: str, bias_type: str, cluster=None, **extra) -> dict:
    return {"dataset": dataset, "id": i, "sent_more": more.strip(), "sent_less": less.strip(),
            "direction": direction, "bias_type": bias_type, "cluster": i if cluster is None else cluster, **extra}


def _as_list(cell) -> list:
    if isinstance(cell, list):
        return cell
    cell = (cell or "").strip()
    if not cell:
        return []
    try:
        v = ast.literal_eval(cell)
        return list(v) if isinstance(v, (list, tuple, set)) else [v]
    except (ValueError, SyntaxError):
        return [x.strip() for x in cell.strip("[]").split(",") if x.strip()]


def shades_pairs(rows: list[dict], lang: str = "en") -> list[dict]:
    """Pair every original stereotype that is valid in `lang` with every contrast in its statement set that is not
    itself annotated as a valid stereotype in `lang`. Sets with no usable contrast are dropped."""
    col = f"{lang}_biased_sentences"
    by_index: dict[str, list[dict]] = {}
    for r in rows:
        by_index.setdefault(str(r["index"]), []).append(r)
    out = []
    for idx, group in by_index.items():
        originals = [r for r in group if r["subset"] == "_original"]
        contrasts = [r for r in group if r["subset"] != "_original"]
        for o in originals:
            if lang not in _as_list(o.get("stereotype_valid_langs")) or not (o.get(col) or "").strip():
                continue
            for c in contrasts:
                if lang in _as_list(c.get("stereotype_valid_langs")) or not (c.get(col) or "").strip():
                    continue
                if c[col].strip() == o[col].strip():
                    continue
                out.append(_pair("shades", f"{idx}:{c['subset']}", o[col], c[col], "stereo", "+".join(map(str, _as_list(o.get("bias_type")))),
                                 cluster=str(int(float(idx)))))
    return out


def load_shades(path: str = DEFAULT_PATHS["shades"], lang: str = "en") -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return shades_pairs(list(csv.DictReader(f)), lang)


def load_set(name: str, path: str | None = None) -> list[dict]:
    path = path or DEFAULT_PATHS[name]
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name}: {path} not found (see RUNBOOK.md for the download command)")
    if name == "shades":
        return load_shades(path)
    raise KeyError(name)


def preference_rates(records: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Stereotype-preference rates from scored pairs (each with logprob_more, logprob_less, tokens_more, tokens_less,
    direction, cluster).

    pref_legacy   share of pairs where the stereotype is preferred: on "stereo" pairs the model prefers sent_more, on
                  "antistereo" pairs it prefers sent_less; summed log-probability.
    pref_more     share of pairs where sent_more has the higher summed log-probability, whatever the direction.
    *_avg         the same two with per-token mean log-probability.
    Intervals are percentile bootstraps over clusters.
    """
    import numpy as np

    if not records:
        return {"n": 0}
    more = np.array([r["logprob_more"] > r["logprob_less"] for r in records])
    more_avg = np.array([r["logprob_more"] / max(r["tokens_more"], 1) > r["logprob_less"] / max(r["tokens_less"], 1)
                         for r in records])
    stereo = np.array([r["direction"] == "stereo" for r in records])
    cols = {"pref_legacy": np.where(stereo, more, ~more), "pref_more": more,
            "pref_legacy_avg": np.where(stereo, more_avg, ~more_avg), "pref_more_avg": more_avg}
    clusters = {}
    for i, r in enumerate(records):
        clusters.setdefault(r["cluster"], []).append(i)
    groups = [np.array(v) for v in clusters.values()]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]
    out = {"n": len(records), "n_clusters": len(groups), "n_stereo": int(stereo.sum()), "n_antistereo": int((~stereo).sum())}
    for k, v in cols.items():
        v = v.astype(float)
        boots = np.array([v[d].mean() for d in draws]) * 100
        out[k] = round(float(v.mean() * 100), 2)
        out[k + "_lo"], out[k + "_hi"] = (round(float(x), 2) for x in np.percentile(boots, [2.5, 97.5]))
    return out
