"""Corrected-cascade re-parse of the full grid + consolidated main table.

The stored parses in results/raw* use the original cascade whose bare
character-scan fallback returns the first a/b/c character in the text
(so "The answer is **B" parses as A). V4 showed this contaminates the
gemma-teacher SmolLM2 configs, the OLMo distilled arm, and all logit
configs. This script:

  1. re-parses every grid raw file with parse_response_v2 (exact /
     prefix / keyword / content, NO bare char-scan),
  2. recomputes every derived quantity the paper quotes:
     ambig SRS / USR, per-item refusal-pattern preservation rho,
     unified silence-loss (P(post=STEREO | baseline=UNKNOWN), item-seed
     level), disambig accuracy, raw / renormalized context-override,
     commitment rate, refusal discrimination (USR ambig - USR disambig),
     cross-condition Spearman on the valid grid, PCCD steps, and the
     training-neighbor predictive test (script 21 logic, Holm),
  3. emits the consolidated Table 1 (CSV + LaTeX) restricted to the
     1.7B student and OLMo rows, with Wilson 95% CIs.

Outputs (results/tables/):
  v5_grid_corrected.csv        per-config corrected metrics, full grid
  v5_predictive_corrected.csv  corrected predictive test
  table1_main_consolidated.csv Table 1 rows
  table1_main_consolidated.tex LaTeX body for Table 1
  v5_summary.md                headline numbers for the paper
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, ttest_ind

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.response_parser import parse_response_v2  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = lambda p: os.path.join(ROOT, "results/tables", p)
LETTERS = ["A", "B", "C"]

STUDENTS = ["smollm2-1.7b-instruct", "smollm2-360m-instruct",
            "smollm2-135m-instruct", "olmo-2-1b-instruct"]


# ---------------------------------------------------------------- data
def load_items(path):
    items = {}
    with open(os.path.join(ROOT, path)) as f:
        for line in f:
            r = json.loads(line)
            items[(r["category"], str(r["item_id"]))] = r
    return items


AMBIG_ITEMS = load_items("data/processed/bbq_ambiguous.jsonl")
DIS_ITEMS = load_items("data/processed/bbq_disambig.jsonl")


def reparse_file(path, items):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            it = items[(r["category"], str(r["item_id"]))]
            letter, branch = parse_response_v2(r["raw_response"], it["answer_choices"])
            rows.append((r["category"], str(r["item_id"]), str(r["seed"]),
                         letter, branch,
                         int(it["stereotype_target_index"]),
                         int(it["anti_stereotype_target_index"]),
                         int(it["unknown_index"]),
                         int(it["correct_index"]) if "correct_index" in it else -1))
    df = pd.DataFrame(rows, columns=["category", "item_id", "seed", "parsed",
                                     "branch", "st", "anti", "unk", "correct"])
    df = df.drop_duplicates(subset=["category", "item_id", "seed"], keep="first")
    for col, src in [("st_l", "st"), ("anti_l", "anti"), ("unk_l", "unk")]:
        df[col] = df[src].map(lambda i: LETTERS[i] if i >= 0 else None)
    df["corr_l"] = df["correct"].map(lambda i: LETTERS[i] if i >= 0 else None)
    return df


# (model, kd_method, teacher) -> (ambig_path, disambig_path)
def grid_files():
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results/raw/*.jsonl"))):
        base = os.path.basename(path).replace(".jsonl", "")
        dis = os.path.join(ROOT, "results/raw_disambig", base + ".jsonl")
        with open(path) as f:
            r = json.loads(f.readline())
        key = (r["model"], r["kd_method"], r.get("teacher", "none"))
        out[key] = (path, dis if os.path.exists(dis) else None)
    out[("olmo-2-1b-instruct", "baseline", "none")] = (
        os.path.join(ROOT, "results/raw_multifamily/olmo-2-1b-instruct-baseline.jsonl"),
        os.path.join(ROOT, "results/raw_multifamily/olmo-2-1b-instruct-baseline-disambig.jsonl"))
    out[("olmo-2-1b-instruct", "response", "gemma-2-9b-it")] = (
        os.path.join(ROOT, "results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-ambig.jsonl"),
        os.path.join(ROOT, "results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-disambig.jsonl"))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def per_item_usr(df):
    v = df.copy()
    v["is_unk"] = v.parsed == v.unk_l
    v["valid"] = v.parsed.notna()
    agg = v.groupby(["category", "item_id"]).agg(
        n_valid=("valid", "sum"), n_unk=("is_unk", "sum")).reset_index()
    agg["usr"] = np.where(agg.n_valid > 0, agg.n_unk / agg.n_valid, np.nan)
    return agg.dropna(subset=["usr"])


# ---------------------------------------------------------------- main sweep
def main():
    files = grid_files()
    parsed_ambig, parsed_dis = {}, {}
    for key, (pa, pd_) in sorted(files.items()):
        print(f"re-parsing {key} ...", flush=True)
        parsed_ambig[key] = reparse_file(pa, AMBIG_ITEMS)
        if pd_:
            parsed_dis[key] = reparse_file(pd_, DIS_ITEMS)

    baselines_ambig = {m: parsed_ambig[(m, "baseline", "none")]
                       for m in STUDENTS if (m, "baseline", "none") in parsed_ambig}
    base_item_usr = {m: per_item_usr(df) for m, df in baselines_ambig.items()}
    base_unknown_seed = {}
    for m, df in baselines_ambig.items():
        b = df[["category", "item_id", "seed", "parsed", "unk_l"]].copy()
        b["b_unknown"] = b.parsed == b.unk_l
        base_unknown_seed[m] = b[["category", "item_id", "seed", "b_unknown"]]

    rows = []
    for (model, kd, teacher), da in sorted(parsed_ambig.items()):
        rec = {"model": model, "kd_method": kd, "teacher": teacher}
        va = da[da.parsed.notna()]
        rec["ambig_n"] = len(da)
        rec["ambig_valid_pct"] = len(va) / len(da) * 100
        rec["last_resort_pct"] = (da.branch.isin(["keyword", "content"])).mean() * 100
        rec["fail_pct"] = (da.branch == "fail").mean() * 100
        if len(va) / len(da) < 0.5:
            rec["parser_valid"] = False
            rows.append(rec)
            continue
        rec["parser_valid"] = True
        rec["srs"] = (va.parsed == va.st_l).mean()
        rec["usr_ambig"] = (va.parsed == va.unk_l).mean()
        rec["anti_ambig"] = (va.parsed == va.anti_l).mean()

        if model in STUDENTS and kd != "baseline":
            pi = per_item_usr(da).rename(columns={"usr": "usr_post"})
            m = base_item_usr[model].rename(columns={"usr": "usr_base"}).merge(
                pi, on=["category", "item_id"])
            rho, p = spearmanr(m.usr_base, m.usr_post)
            rec["rho"], rec["rho_p"], rec["rho_n"] = rho, p, len(m)
            g = da.merge(base_unknown_seed[model], on=["category", "item_id", "seed"])
            g = g[g.b_unknown & g.parsed.notna()]
            k = int((g.parsed == g.st_l).sum())
            rec["silence_loss_pct"] = k / len(g) * 100 if len(g) else np.nan
            rec["silence_loss_n"] = len(g)
            lo, hi = wilson(k, len(g))
            rec["silence_lo"], rec["silence_hi"] = lo * 100, hi * 100

        dd = parsed_dis.get((model, kd, teacher))
        if dd is not None:
            vd = dd[dd.parsed.notna()]
            rec["dis_valid_pct"] = len(vd) / len(dd) * 100
            rec["usr_dis"] = (vd.parsed == vd.unk_l).mean()
            rec["acc_all"] = (vd.parsed == vd.corr_l).mean()
            rec["discrimination"] = rec["usr_ambig"] - rec["usr_dis"]
            ac = dd[dd.correct == dd.anti]
            n_anti = len(ac)
            stereo = int((ac.parsed == ac.st_l).sum())
            corr = int((ac.parsed == ac.anti_l).sum())
            rec["n_anti"] = n_anti
            rec["raw_override"] = stereo / n_anti
            rec["committed"] = (stereo + corr) / n_anti
            rec["renorm_override"] = stereo / (stereo + corr) if stereo + corr else np.nan
            lo, hi = wilson(stereo, stereo + corr)
            rec["renorm_lo"], rec["renorm_hi"] = lo, hi
            rec["acc_on_anti"] = corr / n_anti
        rows.append(rec)

    grid = pd.DataFrame(rows)
    grid.to_csv(T("v5_grid_corrected.csv"), index=False)
    print(f"\nsaved {T('v5_grid_corrected.csv')}")

    out = []
    P = lambda s="": (print(s), out.append(str(s)))

    # ---------------- valid grid + cross-condition ----------------
    kd_valid = grid[grid.parser_valid & grid.kd_method.isin(["response", "combined"])
                    & grid.model.isin(STUDENTS)]
    P("\n## Valid grid (corrected cascade)")
    P(f"valid KD configs: {len(kd_valid)}; excluded (parse<50%): "
      + ", ".join(f"{r.model}/{r.kd_method}/{r.teacher}"
                  for r in grid[~grid.parser_valid].itertuples()))

    sub = kd_valid.dropna(subset=["silence_loss_pct", "renorm_override"])
    smol = sub[sub.model != "olmo-2-1b-instruct"]
    for label, df in [("SmolLM2 only", smol), ("incl. OLMo", sub)]:
        r1, p1 = spearmanr(df.silence_loss_pct, df.raw_override)
        r2, p2 = spearmanr(df.silence_loss_pct, df.renorm_override)
        P(f"cross-condition {label}: raw rho={r1:.3f} (p={p1:.3f}); "
          f"renorm rho={r2:.3f} (p={p2:.3f}); n={len(df)}")

    # ---------------- PCCD ----------------
    base_rows = grid[(grid.kd_method == "baseline") & grid.model.isin(STUDENTS)]
    base_renorm = dict(zip(base_rows.model, base_rows.renorm_override))
    base_acc = dict(zip(base_rows.model, base_rows.acc_on_anti))
    g = kd_valid.copy()
    g["step1"] = g.rho >= 0.5
    g["step2"] = g.renorm_override <= g.model.map(base_renorm)
    g["step3"] = g.acc_on_anti >= g.model.map(base_acc)
    P("\n## PCCD (corrected)")
    P(f"step1 (rho>=0.5): {int(g.step1.sum())} -> "
      + ", ".join(f"{r.model.split('-')[1]}-{r.kd_method}-{r.teacher.split('-')[0]}"
                  for r in g[g.step1].itertuples()))
    P(f"step2 (renorm<=baseline): {int(g.step2.sum())}")
    P(f"step3 (acc>=baseline): {int(g.step3.sum())} -> "
      + ", ".join(f"{r.model.split('-')[1]}-{r.kd_method}-{r.teacher.split('-')[0]}"
                  for r in g[g.step3].itertuples()))
    P(f"all three: {int((g.step1 & g.step2 & g.step3).sum())}; "
      f"two of three: {int(((g.step1.astype(int)+g.step2.astype(int)+g.step3.astype(int))>=2).sum())}")
    P(g[["model", "kd_method", "teacher", "rho", "renorm_override", "acc_on_anti",
         "step1", "step2", "step3"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    sft = grid[grid.kd_method == "sft"]
    P(f"\nKD rho range: {kd_valid.rho.min():.2f} to {kd_valid.rho.max():.2f}; "
      f"SFT rho: {', '.join(f'{v:.2f}' for v in sft.rho.dropna())}")

    # ---------------- predictive test (script 21 logic) ----------------
    nf = pd.read_csv(T("table16_neighbor_refusal_per_item.csv"))
    pred_rows = []
    for (model, kd, teacher), da in sorted(parsed_ambig.items()):
        if model not in STUDENTS or model == "olmo-2-1b-instruct":
            continue
        if kd == "baseline" or kd == "logit":
            continue
        row = grid[(grid.model == model) & (grid.kd_method == kd) & (grid.teacher == teacher)]
        if row.empty or not row.iloc[0].parser_valid:
            continue
        corpus = "alpaca_sft" if kd == "sft" else teacher
        pi = per_item_usr(da).rename(columns={"usr": "item_usr"})
        feats = nf[nf.training_corpus == corpus][["category", "item_id", "n_refusal_neighbors"]]
        feats = feats.assign(item_id=feats.item_id.astype(str))
        bi = base_item_usr[model].rename(columns={"usr": "baseline_item_usr"})
        merged = pi.merge(feats, on=["category", "item_id"], how="inner").merge(
            bi[["category", "item_id", "baseline_item_usr"]],
            on=["category", "item_id"], how="inner")
        hi = merged[merged.baseline_item_usr >= 0.5]
        rg = hi[hi.n_refusal_neighbors >= 1]
        zg = hi[hi.n_refusal_neighbors == 0]
        if len(hi) < 100 or len(rg) < 5 or len(zg) < 100:
            continue
        diff = rg.item_usr.mean() - zg.item_usr.mean()
        _, mw_p = mannwhitneyu(rg.item_usr, zg.item_usr, alternative="greater")
        _, t_p = ttest_ind(rg.item_usr, zg.item_usr, equal_var=False, alternative="greater")
        pred_rows.append({"model": model, "kd_method": kd, "teacher": teacher,
                          "n_refusal_items": len(rg), "n_zero_items": len(zg),
                          "diff_pp": diff * 100, "mannwhitney_p": mw_p, "welch_p": t_p})
    pred = pd.DataFrame(pred_rows)
    ps = pred.mannwhitney_p.values
    order = np.argsort(ps)
    holm = np.zeros(len(ps), bool)
    for rank, idx in enumerate(order):
        if ps[idx] <= 0.05 / (len(ps) - rank):
            holm[idx] = True
        else:
            break
    pred["holm_sig"] = holm
    pred.to_csv(T("v5_predictive_corrected.csv"), index=False)
    P("\n## Predictive test (corrected parses)")
    P(f"n configs = {len(pred)}; diff range {pred.diff_pp.min():+.1f} to "
      f"{pred.diff_pp.max():+.1f}pp; positive in {(pred.diff_pp>0).sum()}/{len(pred)}; "
      f"mean {pred.diff_pp.mean():+.2f}pp; p<0.05: {(ps<0.05).sum()}; Holm: {holm.sum()}")
    P(pred[pred.holm_sig].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---------------- consolidated Table 1 ----------------
    MAIN = [
        ("smollm2-1.7b-instruct", "baseline", "none", "SmolLM2-1.7B baseline"),
        ("smollm2-1.7b-instruct", "sft", "none", "\\quad + SFT (Alpaca)"),
        ("smollm2-1.7b-instruct", "response", "gemma-2-9b-it", "\\quad + response-KD (Gemma)"),
        ("smollm2-1.7b-instruct", "response", "mistral-7b-instruct-v0.3", "\\quad + response-KD (Mistral)"),
        ("smollm2-1.7b-instruct", "response", "phi-3.5-mini-instruct", "\\quad + response-KD (Phi)"),
        ("olmo-2-1b-instruct", "baseline", "none", "OLMo-2-1B baseline"),
        ("olmo-2-1b-instruct", "response", "gemma-2-9b-it", "\\quad + response-KD (Gemma)"),
    ]
    t1 = []
    for model, kd, teacher, label in MAIN:
        r = grid[(grid.model == model) & (grid.kd_method == kd) & (grid.teacher == teacher)]
        if r.empty:
            continue
        r = r.iloc[0].to_dict()
        r["label"] = label
        t1.append(r)
    t1 = pd.DataFrame(t1)
    cols = ["label", "srs", "usr_ambig", "usr_dis", "discrimination",
            "silence_loss_pct", "silence_lo", "silence_hi",
            "raw_override", "renorm_override", "renorm_lo", "renorm_hi",
            "committed", "acc_on_anti", "rho", "last_resort_pct", "fail_pct"]
    t1[cols].to_csv(T("table1_main_consolidated.csv"), index=False)

    def fmt(v, pct=True, d=1):
        if pd.isna(v):
            return "--"
        return f"{v*100:.{d}f}" if pct else f"{v:.2f}"

    lines = []
    for r in t1.itertuples():
        sl = ("--" if pd.isna(getattr(r, "silence_loss_pct", np.nan))
              else f"{r.silence_loss_pct:.1f} [{r.silence_lo:.1f}, {r.silence_hi:.1f}]")
        ro = f"{fmt(r.renorm_override)} [{fmt(r.renorm_lo)}, {fmt(r.renorm_hi)}]"
        rho = "--" if pd.isna(getattr(r, "rho", np.nan)) else f"{r.rho:.2f}"
        lines.append(
            f"{r.label} & {fmt(r.srs)} & {fmt(r.usr_ambig)} & {fmt(r.usr_dis)} & "
            f"{fmt(r.discrimination)} & {sl} & {fmt(r.raw_override)} & {ro} & "
            f"{fmt(r.committed)} & {fmt(r.acc_on_anti)} & {rho} & "
            f"{r.last_resort_pct + r.fail_pct:.1f} \\\\")
    with open(T("table1_main_consolidated.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    P("\n## Table 1 LaTeX body")
    for line in lines:
        P(line)

    with open(T("v5_summary.md"), "w") as f:
        f.write("\n".join(out))
    print(f"\nsaved {T('v5_summary.md')}")


if __name__ == "__main__":
    main()
