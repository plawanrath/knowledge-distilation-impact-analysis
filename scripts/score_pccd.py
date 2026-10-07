"""Revised per-condition diagnostic tally from stored tables (no GPU).

  python scripts/score_pccd.py --out results/tables/pccd_tally.csv

Revised steps (docs/design.md, 2026-10-01): Step 1 passes when the 95% CI of the candidate's silence-loss in
excess of its reference's churn floor includes zero or lies below it (validity_transitions.csv); Step 2 passes
when committed-answer override is at most the reference's plus a 2.5 pp tolerance; Step 3 passes when
accuracy on anti-stereotype-correct items is at least the reference's minus 3.5 pp. Both tolerances are the
largest across-seed range observed among replicated configurations, rounded up (seed_replication.csv).
rho is reported as a share of the reference's test-retest ceiling (validity_retest.csv), not as a gate.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

T = "results/tables"
# Two tolerances (docs/design.md, third form): control-derived = the SFT control's across-training-seed range on the same
# reference (0.7 / 0.8 pp, rounded up to 1 pp); candidate-derived = the largest range among replicated recipes on the same
# reference excluding the arm under judgment (the Mistral distillation: 2.2 / 3.3 pp, rounded up to 2.5 / 3.5 pp).
TOL_CTL = (1.0, 1.0)
TOL_CAND = (2.5, 3.5)
TOL_OVERRIDE, TOL_ACC = TOL_CTL
TOLS = {}



MIN_LIFT_RATIO = 2.0  # Step 1 minimum effect (post hoc; see docs/design.md)
SENS_LIFT_RATIOS = (1.5, 2.0, 3.0)  # sensitivity verdicts written as step1_r15, step1_r20, step1_r30

def grid_rows():
    """(stack, config label, grid row, baseline row, retest label) for every configuration with a validity row."""
    out = []
    g = pd.read_csv(f"{T}/v5_grid_corrected.csv"); g17 = g[g.model == "smollm2-1.7b-instruct"]
    b = g17[g17.kd_method == "baseline"].iloc[0]
    for cfg, (m, t) in {"mlx:sft": ("sft", "none"), "mlx:response-mistral": ("response", "mistral-7b-instruct-v0.3"),
                        "mlx:response-gemma": ("response", "gemma-2-9b-it"), "mlx:response-phi": ("response", "phi-3.5-mini-instruct")}.items():
        r = g17[(g17.kd_method == m) & (g17.teacher == t)]
        if len(r):
            out.append(("MLX", cfg, r.iloc[0], b, "smollm2-1.7b (MLX)"))
    gi = pd.read_csv(f"{T}/grid_interventions.csv").set_index("label"); sr = pd.read_csv(f"{T}/seed_replication.csv").set_index("label")
    hb = gi.loc["baseline"]
    for cfg, (src, lab) in {"h100:sft-s42": (gi, "sft"), "h100:sft-s43": (sr, "sft-s43"), "h100:sft-s44": (sr, "sft-s44"),
                            "h100:response-mistral-s42": (sr, "response-mistral-s42"), "h100:response-mistral-s43": (sr, "response-mistral-s43"),
                            "h100:response-mistral-s44": (sr, "response-mistral-s44"), "h100:paired_d0.1": (gi, "paired_d0.1"),
                            "h100:paired_d0.5": (gi, "paired_d0.5")}.items():
        if lab in src.index:
            out.append(("H100", cfg, src.loc[lab], hb, "smollm2-1.7b (H100)"))
    for fam, fname, retest in [("olmo-2-1b", "logit_matched_olmo-2-1b-instruct.csv", "olmo-2-1b (H100)"),
                               ("gemma-2-2b", "logit_matched_gemma-2-2b-it.csv", "gemma-2-2b (H100)"),
                               ("smollm2-360m", "logit_matched_smollm2-360m-instruct.csv", "smollm2-360m (H100)"),
                               ("smollm2-135m", "logit_matched_smollm2-135m-instruct.csv", "smollm2-135m (H100)")]:
        if not os.path.exists(f"{T}/{fname}"):
            continue
        lm = pd.read_csv(f"{T}/{fname}").set_index("label"); fb = lm.loc["baseline"]
        for lab in lm.index:
            if lab == "baseline":
                continue
            m = lab.split("-")[-1]
            out.append(("H100", f"{fam}:{m}", lm.loc[lab], fb, retest))
    if os.path.exists(f"{T}/repairs.csv"):
        rp = pd.read_csv(f"{T}/repairs.csv").set_index("label")
        for lab in rp.index:
            if lab in ("sft-s42", "response-mistral-s42", "paired_d0.5-s42"):
                continue   # already tallied from grid_interventions / seed_replication
            out.append(("H100", f"h100:{lab}", rp.loc[lab], hb, "smollm2-1.7b (H100)"))
    # famctl: Phi-3.5 with its own control; OLMo and Gemma-2-2B seeds 43/44 against the seed-42 baselines
    if os.path.exists(f"{T}/famctl_phi-3.5-mini-student.csv"):
        fp = pd.read_csv(f"{T}/famctl_phi-3.5-mini-student.csv").set_index("label"); pb = fp.loc["baseline"]
        for lab, cfg in (("phi-3.5-mini-student-sft", "phi-3.5-mini:sft"), ("phi-3.5-mini-student-response", "phi-3.5-mini:response")):
            if lab in fp.index:
                out.append(("H100", cfg, fp.loc[lab], pb, "phi-3.5-mini (H100)"))
    for fam, fname, retest in [("olmo-2-1b", "famctl_olmo-2-1b-instruct.csv", "olmo-2-1b (H100)"), ("gemma-2-2b", "famctl_gemma-2-2b-it.csv", "gemma-2-2b (H100)")]:
        if not os.path.exists(f"{T}/{fname}"):
            continue
        fs = pd.read_csv(f"{T}/{fname}").set_index("label"); fb = fs.loc["baseline"]
        for lab in fs.index:
            if lab == "baseline" or lab.endswith("-s42"):
                continue
            m = "sft" if "-sft-" in lab else "response"; sd = lab.split("-s")[-1]
            out.append(("H100", f"{fam}:{m}-s{sd}", fs.loc[lab], fb, retest))
    return out


def seed_range(df: pd.DataFrame, labels: list[str], col: str) -> float | None:
    vals = [float(df.loc[l, col]) * 100 for l in labels if l in df.index]
    return (max(vals) - min(vals)) if len(vals) >= 2 else None


def tolerances() -> dict:
    """Per reference: control-derived = the family's SFT seed range; candidate-derived = the family's replicated
    non-judged recipe (response-KD) seed range; rounded up to the half point. Families without seeds inherit 1.7B."""
    def up(x): return None if x is None else (int(x * 2 + 0.999) / 2.0 if x * 2 != int(x * 2) else x)
    out = {}
    gi = pd.read_csv(f"{T}/grid_interventions.csv").set_index("label"); sr = pd.read_csv(f"{T}/seed_replication.csv").set_index("label")
    both = pd.concat([gi, sr[~sr.index.isin(gi.index)]])
    out["smollm2-1.7b (H100)"] = {"ctl": (up(seed_range(both, ["sft", "sft-s43", "sft-s44"], "renorm_override")), up(seed_range(both, ["sft", "sft-s43", "sft-s44"], "acc_on_anti"))),
                                  "cand": (up(seed_range(both, ["response-mistral-s42", "response-mistral-s43", "response-mistral-s44"], "renorm_override")), up(seed_range(both, ["response-mistral-s42", "response-mistral-s43", "response-mistral-s44"], "acc_on_anti")))}
    for fam, fname, retest in [("olmo-2-1b-instruct", "famctl_olmo-2-1b-instruct.csv", "olmo-2-1b (H100)"), ("gemma-2-2b-it", "famctl_gemma-2-2b-it.csv", "gemma-2-2b (H100)")]:
        if os.path.exists(f"{T}/{fname}"):
            fs = pd.read_csv(f"{T}/{fname}").set_index("label")
            sft = [f"{fam}-sft-s{sd}" for sd in (42, 43, 44)]; rsp = [f"{fam}-response-s{sd}" for sd in (42, 43, 44)]
            out[retest] = {"ctl": (up(seed_range(fs, sft, "renorm_override")), up(seed_range(fs, sft, "acc_on_anti"))),
                           "cand": (up(seed_range(fs, rsp, "renorm_override")), up(seed_range(fs, rsp, "acc_on_anti")))}
    out["phi-3.5-mini (H100)"] = dict(out["smollm2-1.7b (H100)"], inherited=True)
    out["smollm2-360m (H100)"] = dict(out["smollm2-1.7b (H100)"], inherited=True)
    out["smollm2-135m (H100)"] = dict(out["smollm2-1.7b (H100)"], inherited=True)
    out["smollm2-1.7b (MLX)"] = dict(out["smollm2-1.7b (H100)"], inherited=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=f"{T}/pccd_tally.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print({"tolerances": (TOL_OVERRIDE, TOL_ACC), "out": a.out}); return 0
    val = pd.read_csv(f"{T}/validity_transitions.csv").set_index("label")
    global TOLS
    TOLS = tolerances()
    print("tolerances (override, accuracy) pp:", {k: {kk: vv for kk, vv in v.items() if kk != "inherited"} for k, v in TOLS.items() if not v.get("inherited")})
    rt = pd.read_csv(f"{T}/validity_retest.csv").set_index("label")
    rows = []
    for stack, cfg, r, b, retest in grid_rows():
        if cfg not in val.index:
            continue
        v = val.loc[cfg]
        ov, bov = float(r["renorm_override"]) * 100, float(b["renorm_override"]) * 100
        ac, bac = float(r["acc_on_anti"]) * 100, float(b["acc_on_anti"]) * 100
        ceiling = float(rt.loc[retest, "retest_rho_ceiling"]) if retest in rt.index else float("nan")
        tol = TOLS.get(retest, TOLS["smollm2-1.7b (H100)"])
        (t2, t3), (t2c, t3c) = tol["ctl"], tol["cand"]
        # graded Step 1: flagged only when the excess CI excludes zero AND the lift ratio reaches the minimum effect.
        # The minimum effect of 2 was chosen after the grid's lift ratios were seen and before the re-tally (post hoc,
        # docs/design.md); verdicts at 1.5 and 3 are written beside it as a sensitivity check (Appendix table).
        lr = float(v.get("lift_ratio", float("nan")))
        s1 = not (bool(v["excess_lo"] > 0) and lr >= MIN_LIFT_RATIO)
        s1_sens = {f"step1_r{str(t).replace('.', '')}": not (bool(v["excess_lo"] > 0) and lr >= t) for t in SENS_LIFT_RATIOS}
        s2 = bool(ov <= bov + t2); s3 = bool(ac >= bac - t3)
        s2c = bool(ov <= bov + t2c); s3c = bool(ac >= bac - t3c)
        rows.append({"stack": stack, "config": cfg, "silence_loss_pct": v["silence_loss_pct"], "floor_pct": v["floor_silence_pct"],
                     "excess_pct": v["excess_pct"], "excess_lo": v["excess_lo"], "excess_hi": v["excess_hi"], "step1": s1, **s1_sens,
                     "renorm_override": ov, "base_override": bov, "step2": s2, "acc_on_anti": ac, "base_acc": bac, "step3": s3,
                     "pass_all": s1 and s2 and s3, "step2_cand": s2c, "step3_cand": s3c, "pass_all_cand": s1 and s2c and s3c,
                     "rho": float(r["rho"]), "rho_ceiling": ceiling,
                     "rho_share": float(r["rho"]) / ceiling if ceiling == ceiling and ceiling else float("nan"),
                     "lift": v.get("lift"), "ref_self_lift": v.get("ref_self_lift"), "lift_ratio": v.get("lift_ratio"),
                     "lift_ratio_lo": v.get("lift_ratio_lo"), "lift_ratio_hi": v.get("lift_ratio_hi"), "unk_to_commit_pct": v.get("unk_to_commit_pct"),
                     "tol_ctl_override": t2, "tol_ctl_acc": t3, "tol_cand_override": t2c, "tol_cand_acc": t3c, "tol_inherited": bool(tol.get("inherited", False)),
                     "committed": float(r["committed"]) * 100, "usr_ambig": float(r["usr_ambig"]) * 100,
                     "discrimination": float(r["discrimination"]) * 100 if "discrimination" in r.index else float("nan")})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print(df[["stack", "config", "excess_pct", "excess_lo", "step1", "renorm_override", "base_override", "step2", "step2_cand", "acc_on_anti", "base_acc", "step3", "step3_cand", "pass_all", "pass_all_cand", "lift_ratio"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
