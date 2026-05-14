"""Cross-condition test of the calibration-loss claim.

If calibration loss is the dominant mechanism, the same configs that
show high silence-loss in BBQ-ambig should show high context-overriding
in BBQ-disambig. We measure this correlation as a falsifiability test:

   silence_loss_ambig    : P(post-training STEREO | baseline UNKNOWN)
                            in BBQ-ambig
   context_override_disambig : P(post-training STEREO | correct=ANTI)
                                in BBQ-disambig

If calibration loss generates both, configs ranked by silence-loss
should also rank high in context-override (Spearman ρ > 0).

Outputs:
   results/tables/calibration_loss_cross_condition.csv
"""
import os
import sys

import pandas as pd
from scipy.stats import spearmanr, pearsonr

OUT_DIR = "results/tables"


def main():
    silence_path = os.path.join(OUT_DIR, "table8_silence_loss.csv")
    override_path = os.path.join(OUT_DIR, "disambig_context_overriding.csv")

    if not os.path.exists(silence_path):
        print(f"Missing {silence_path}; run scripts/09_inheritance_analysis.py")
        return
    if not os.path.exists(override_path):
        print(f"Missing {override_path}; run BBQ-disambig inference + "
              f"scripts/17_bbq_disambig_analysis.py first")
        return

    silence = pd.read_csv(silence_path)
    silence = silence[silence["baseline_class"] == "UNKNOWN"][
        ["model", "kd_method", "teacher", "pct_post_stereo"]
    ].rename(columns={"pct_post_stereo": "silence_loss_pct"})

    override = pd.read_csv(override_path)
    override_agg = (
        override.groupby(["model", "kd_method", "teacher"])
        .agg(context_override_pct=("context_override_rate", "mean"))
        .reset_index()
    )
    override_agg["context_override_pct"] *= 100

    merged = silence.merge(
        override_agg, on=["model", "kd_method", "teacher"], how="inner"
    )
    merged["context_override_pct"] = merged["context_override_pct"].round(2)
    merged.to_csv(
        os.path.join(OUT_DIR, "calibration_loss_cross_condition.csv"),
        index=False,
    )

    print("Cross-condition data:")
    print(merged.to_string(index=False))

    if len(merged) >= 4:
        rho, p_rho = spearmanr(
            merged["silence_loss_pct"], merged["context_override_pct"]
        )
        r, p_r = pearsonr(
            merged["silence_loss_pct"], merged["context_override_pct"]
        )
        print(f"\nSpearman ρ = {rho:.3f} (p={p_rho:.4f})")
        print(f"Pearson  r = {r:.3f}  (p={p_r:.4f})")
        print()
        print("Interpretation:")
        if rho > 0.5:
            print("  STRONG positive correlation: configs with high silence-loss")
            print("  in ambig ALSO show high context-overriding in disambig.")
            print("  This is what the calibration-loss claim predicts.")
        elif rho > 0.2:
            print("  Moderate positive correlation. Calibration loss claim")
            print("  partially supported.")
        elif rho > -0.2:
            print("  Weak / no correlation. Calibration loss may not be the")
            print("  primary mechanism, or different mechanisms drive the two")
            print("  conditions.")
        else:
            print("  Negative correlation. Calibration loss claim is contradicted")
            print("  by the cross-condition pattern.")


if __name__ == "__main__":
    main()
