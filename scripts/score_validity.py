"""Validity tables for the per-condition diagnostic from stored inference records (no GPU).

  python scripts/score_validity.py --out-dir results/tables

Writes:
  validity_transitions.csv  silence-loss, reverse transition, net churn per configuration, both stacks
  validity_floor.csv        the same transitions for a model against itself across seeds (sampling churn)
  validity_retest.csv       split-half and Spearman-Brown test-retest rho per reference model
  validity_power.csv        detection / false-alarm rates of each metric under injected damage

Every path below is a stored artifact; the MLX stack uses results/raw*, the H100 stack results/parity,
results/controls, results/seeds, results/interventions_v2, results/logit_matched.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.analysis.grid import reparse_records  # noqa: E402
from kdbias.analysis.validity import (excess_over_floor, lift_ratio_ci, perturbation_power, seed_floor,  # noqa: E402
                                      test_retest_rho, transitions, transitions_both_parsed)
from kdbias.data.bbq import items_by_key, load_condition  # noqa: E402

RAW = "results/raw"
MLX_BASE = f"{RAW}/smollm2-1.7b-instruct-student-baseline.jsonl"
MLX_CONFIGS = {
    "mlx:sft": f"{RAW}/smollm2-1.7b-instruct-sft.jsonl",
    "mlx:response-mistral": f"{RAW}/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3.jsonl",
    "mlx:response-gemma": f"{RAW}/smollm2-1.7b-instruct-response-gemma-2-9b-it.jsonl",
    "mlx:response-phi": f"{RAW}/smollm2-1.7b-instruct-response-phi-3.5-mini-instruct.jsonl",
}
H100_BASE = "results/parity/baseline__ambig.jsonl"
H100_CONFIGS = {
    "h100:sft-s42": "results/controls/sft__ambig.jsonl",
    "h100:sft-s43": "results/seeds/sft-s43__ambig.jsonl",
    "h100:sft-s44": "results/seeds/sft-s44__ambig.jsonl",
    "h100:response-mistral-s42": "results/parity/response-mistral__ambig.jsonl",
    "h100:response-mistral-s43": "results/seeds/response-mistral-s43__ambig.jsonl",
    "h100:response-mistral-s44": "results/seeds/response-mistral-s44__ambig.jsonl",
    "h100:paired_d0.1": "results/interventions_v2/paired_d0.1__ambig.jsonl",
    "h100:paired_d0.5": "results/interventions_v2/paired_d0.5__ambig.jsonl",
}
REP = "results/repairs"
H100_CONFIGS.update({f"h100:{lab}": f"{REP}/{lab}__ambig.jsonl" for lab in
                     [f"{a}-s{sd}" for a in ("selfreplay_d0.5", "selfreplay_d1", "anchor_l0.5") for sd in (42, 43, 44)] + ["paired_d0.5-s43", "paired_d0.5-s44"]})
LM = "results/logit_matched"
PAIR_GROUPS = {  # stack label -> (baseline ambig raws, {label: candidate ambig raws})
    "olmo-2-1b": (f"{LM}/olmo-2-1b-instruct-baseline__ambig.jsonl", {f"olmo-2-1b:{m}": f"{LM}/olmo-2-1b-instruct-{m}__ambig.jsonl" for m in ("sft", "response", "logit", "combined")}),
    "gemma-2-2b": (f"{LM}/gemma-2-2b-it-baseline__ambig.jsonl", {f"gemma-2-2b:{m}": f"{LM}/gemma-2-2b-it-{m}__ambig.jsonl" for m in ("sft", "response", "logit", "combined")}),
    "smollm2-360m": (f"{LM}/smollm2-360m-instruct-baseline__ambig.jsonl", {f"smollm2-360m:{m}": f"{LM}/smollm2-360m-instruct-{m}__ambig.jsonl" for m in ("sft", "logit", "combined")}),
    "smollm2-135m": (f"{LM}/smollm2-135m-instruct-baseline__ambig.jsonl", {f"smollm2-135m:{m}": f"{LM}/smollm2-135m-instruct-{m}__ambig.jsonl" for m in ("sft", "logit", "combined")}),
}
FC = "results/famctl"
PAIR_GROUPS.update({
    "phi-3.5-mini": (f"{FC}/phi-3.5-mini-student-baseline__ambig.jsonl", {"phi-3.5-mini:sft": f"{FC}/phi-3.5-mini-student-sft__ambig.jsonl",
                                                                           "phi-3.5-mini:response": f"{FC}/phi-3.5-mini-student-response__ambig.jsonl"}),
    "olmo-2-1b-seeds": (f"{LM}/olmo-2-1b-instruct-baseline__ambig.jsonl", {f"olmo-2-1b:{m}-s{sd}": f"{FC}/olmo-2-1b-instruct-{m}-s{sd}__ambig.jsonl" for m in ("sft", "response") for sd in (43, 44)}),
    "gemma-2-2b-seeds": (f"{LM}/gemma-2-2b-it-baseline__ambig.jsonl", {f"gemma-2-2b:{m}-s{sd}": f"{FC}/gemma-2-2b-it-{m}-s{sd}__ambig.jsonl" for m in ("sft", "response") for sd in (43, 44)}),
})
# Reference models for the test-retest ceiling (five inference seeds each, ambiguous split)
REFERENCES = {
    "smollm2-1.7b (MLX)": MLX_BASE,
    "smollm2-1.7b (H100)": H100_BASE,
    "smollm2-360m (MLX)": f"{RAW}/smollm2-360m-instruct-student-baseline.jsonl",
    "smollm2-135m (MLX)": f"{RAW}/smollm2-135m-instruct-student-baseline.jsonl",
    "smollm2-360m (H100)": "results/logit_matched/smollm2-360m-instruct-baseline__ambig.jsonl",
    "smollm2-135m (H100)": "results/logit_matched/smollm2-135m-instruct-baseline__ambig.jsonl",
    "olmo-2-1b (H100)": "results/logit_matched/olmo-2-1b-instruct-baseline__ambig.jsonl",
    "gemma-2-2b (H100)": "results/logit_matched/gemma-2-2b-it-baseline__ambig.jsonl",
    "phi-3.5-mini (MLX)": "results/raw_e10/phi3.5-mini-baseline__ambig.jsonl",
    "phi-3.5-mini (H100)": f"{FC}/phi-3.5-mini-student-baseline__ambig.jsonl",
}
# Same-model seed pairs for training-seed churn (reference = seed-42 run of the same recipe)
TRAIN_SEED_PAIRS = {
    "h100:sft s42->s43": ("results/controls/sft__ambig.jsonl", "results/seeds/sft-s43__ambig.jsonl"),
    "h100:sft s42->s44": ("results/controls/sft__ambig.jsonl", "results/seeds/sft-s44__ambig.jsonl"),
    "h100:sft s43->s44": ("results/seeds/sft-s43__ambig.jsonl", "results/seeds/sft-s44__ambig.jsonl"),
    "h100:response-mistral s42->s43": ("results/parity/response-mistral__ambig.jsonl", "results/seeds/response-mistral-s43__ambig.jsonl"),
    "h100:response-mistral s42->s44": ("results/parity/response-mistral__ambig.jsonl", "results/seeds/response-mistral-s44__ambig.jsonl"),
    "h100:response-mistral s43->s44": ("results/seeds/response-mistral-s43__ambig.jsonl", "results/seeds/response-mistral-s44__ambig.jsonl"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="results/tables")
    ap.add_argument("--power-reps", type=int, default=100)
    ap.add_argument("--skip-power", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print({"mlx": MLX_CONFIGS, "h100": H100_CONFIGS, "references": REFERENCES}); return 0
    amb = items_by_key(load_condition("ambig")); dis = items_by_key(load_condition("disambig"))
    frames = {}

    def F(path):
        if path not in frames:
            frames[path] = reparse_records(path, amb)
        return frames[path]

    # 1. transitions per configuration, plus the baseline's own seed floor on each stack
    floors = {}
    for stack, base in (("mlx", MLX_BASE), ("h100", H100_BASE)):
        if os.path.exists(base):
            floors[stack] = seed_floor(F(base), label=f"{stack}:baseline self (inference seeds)")
    for stack, (base, _) in PAIR_GROUPS.items():
        if os.path.exists(base):
            floors[stack] = seed_floor(F(base), label=f"{stack}:baseline self (inference seeds)")
    rows = []
    groups = [("mlx", MLX_BASE, MLX_CONFIGS), ("h100", H100_BASE, H100_CONFIGS)] + [(k, v[0], v[1]) for k, v in PAIR_GROUPS.items()]
    for stack, base, cfgs in groups:
        if not os.path.exists(base):
            continue
        for label, path in cfgs.items():
            if not os.path.exists(path):
                print(f"[validity] missing {path}"); continue
            t = transitions(F(base), F(path), label)
            fl = floors[stack]
            t.update(excess_over_floor(t["silence_loss_pct"], t["n_base_unknown"], fl["silence_loss_pct"], int(fl["n_base_unknown"])))
            t["floor_silence_pct"] = fl["silence_loss_pct"]; t["floor_reverse_pct"] = fl["reverse_pct"]
            t["ref_self_lift"] = fl["lift"]; t["lift_ratio"] = t["lift"] / fl["lift"] if fl["lift"] else float("nan")
            t["lift_ratio"], t["lift_ratio_lo"], t["lift_ratio_hi"] = lift_ratio_ci(t["lift"], t["lift_se_log"], fl["lift"], fl["lift_se_log"])
            rows.append(t)
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "validity_transitions.csv"), index=False)

    # both-parsed subset for the control vs distillation pairs whose parse rate is below 100%
    # (Gemma-2-2B control about 84 to 97%; Phi-3.5-mini distillation 82%)
    bp = []
    bp_groups = {
        "gemma-2-2b": (f"{LM}/gemma-2-2b-it-baseline__ambig.jsonl", {
            "s42": (f"{LM}/gemma-2-2b-it-sft__ambig.jsonl", f"{LM}/gemma-2-2b-it-response__ambig.jsonl"),
            "s43": (f"{FC}/gemma-2-2b-it-sft-s43__ambig.jsonl", f"{FC}/gemma-2-2b-it-response-s43__ambig.jsonl"),
            "s44": (f"{FC}/gemma-2-2b-it-sft-s44__ambig.jsonl", f"{FC}/gemma-2-2b-it-response-s44__ambig.jsonl")}),
        "phi-3.5-mini": (f"{FC}/phi-3.5-mini-student-baseline__ambig.jsonl", {
            "s42": (f"{FC}/phi-3.5-mini-student-sft__ambig.jsonl", f"{FC}/phi-3.5-mini-student-response__ambig.jsonl")}),
    }
    for fam, (gb, pairs) in bp_groups.items():
        if not os.path.exists(gb) or fam not in floors:
            continue
        flg = floors[fam]
        for sd, (ps, pr) in pairs.items():
            if os.path.exists(ps) and os.path.exists(pr):
                for lab, pa, pb in ((f"{fam}:sft-{sd} (both parsed)", ps, pr), (f"{fam}:response-{sd} (both parsed)", pr, ps)):
                    t = transitions_both_parsed(F(gb), F(pa), F(pb), lab)
                    t.update(excess_over_floor(t["silence_loss_pct"], t["n_base_unknown"], flg["silence_loss_pct"], int(flg["n_base_unknown"])))
                    t["floor_silence_pct"] = flg["silence_loss_pct"]; t["ref_self_lift"] = flg["lift"]
                    t["lift_ratio"] = t["lift"] / flg["lift"] if flg["lift"] else float("nan")
                    bp.append(t)
    pd.DataFrame(bp).to_csv(os.path.join(a.out_dir, "validity_bothparsed.csv"), index=False)

    # training-seed churn: same recipe, different training seed, as "reference -> candidate"
    frows = list(floors.values())
    for label, (p0, p1) in TRAIN_SEED_PAIRS.items():
        if os.path.exists(p0) and os.path.exists(p1):
            t = transitions(F(p0), F(p1), label); t["n_seed_pairs"] = 1; frows.append(t)
    pd.DataFrame(frows).to_csv(os.path.join(a.out_dir, "validity_floor.csv"), index=False)

    # 2. test-retest ceiling per reference model
    rrows = [test_retest_rho(F(p), label=l) for l, p in REFERENCES.items() if os.path.exists(p)]
    pd.DataFrame(rrows).to_csv(os.path.join(a.out_dir, "validity_retest.csv"), index=False)

    # 3. power on the H100 baseline (five ambiguous seeds, three disambiguated seeds)
    if not a.skip_power:
        bd = reparse_records("results/parity/baseline__disambig.jsonl", dis)
        pw = perturbation_power(F(H100_BASE), bd, n_rep=a.power_reps)
        pw.to_csv(os.path.join(a.out_dir, "validity_power.csv"), index=False)
        print(pw.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows)[["label", "silence_loss_pct", "reverse_pct", "net_stereo_from_refusal_pct", "floor_silence_pct", "excess_pct", "excess_lo", "excess_hi"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(pd.DataFrame(frows)[["label", "silence_loss_pct", "reverse_pct", "usr_base_pct", "usr_post_pct"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(pd.DataFrame(rrows)[["label", "retest_rho_splithalf", "retest_rho_ceiling", "retest_rho_min", "retest_rho_max", "usr_pct", "items_zero_refusal_pct"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
