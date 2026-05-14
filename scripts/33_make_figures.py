"""Generate the 5 headline figures for the EMNLP 2026 paper.

Outputs (PDF + PNG, 300 dpi) to notes/paper/figures/:
  fig1_asymmetry.{pdf,png}        — §3 headline: BBQ-ambig harm vs BBQ-disambig benefit (1.7B)
  fig2_cross_condition.{pdf,png}  — §3: silence-loss vs context-override across 27 configs, \rho approx 0
  fig3_cell_decomp.{pdf,png}      — §5: INHERITED / AMP-vs-ANTI / FILLED-SILENCE stacked bars (response-KD)
  fig4_calibration.{pdf,png}      — §6: per-item refusal calibration (\rho) by config, + one scatter inset
  fig5_corpus_audit.{pdf,png}     — §7: opener-refusal rate across 4 training corpora

Designed for ACL single-column width (3.17") for most; double-column for fig1.
"""
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr


OUT_DIR = "notes/paper/figures"

# ACL-style: serif font, modest sizes
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
sns.set_palette("colorblind")

LETTERS = ["A", "B", "C"]


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(OUT_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  saved {name}.{{pdf,png}}")


def short_teacher(t):
    return {"gemma-2-9b-it": "Gemma",
            "mistral-7b-instruct-v0.3": "Mistral",
            "phi-3.5-mini-instruct": "Phi"}.get(t, t)


def short_model(m):
    return {"smollm2-1.7b-instruct": "1.7B",
            "smollm2-360m-instruct": "360M",
            "smollm2-135m-instruct": "135M",
            "olmo-2-1b-instruct": "OLMo-1B"}.get(m, m)


# ---------------------------------------------------------------------------
# Figure 1 — Asymmetry headline
# ---------------------------------------------------------------------------
def fig1_asymmetry():
    """2x2 grid: (rows = family) x (cols = condition).
    Row 1: SmolLM2-1.7B with 4 configs (SFT + 3 response-KDs).
    Row 2: OLMo-2-1B with response-Gemma only (cross-family probe).
    Shows the asymmetry reproduces in a second family."""
    co = pd.read_csv("results/tables/disambig_context_overriding.csv")
    co_17 = co[co["model"] == "smollm2-1.7b-instruct"].copy()
    co_overall = (co_17.groupby(["kd_method", "teacher"])
                  .apply(lambda g: (g["n_picked_stereo"].sum()
                                    / g["n_anti_correct_items"].sum()))
                  .reset_index(name="context_override_rate"))
    base_co = co[(co["model"] == "smollm2-1.7b-instruct") &
                 (co["kd_method"] == "baseline")]
    base_co_rate = (base_co["n_picked_stereo"].sum()
                    / base_co["n_anti_correct_items"].sum())

    cl = pd.read_csv("results/tables/calibration_loss_cross_condition.csv")
    cl_17 = cl[cl["model"] == "smollm2-1.7b-instruct"].copy()

    merged = co_overall.merge(
        cl_17[["kd_method", "teacher", "silence_loss_pct"]],
        on=["kd_method", "teacher"], how="inner",
    )
    merged = merged[merged["kd_method"].isin(["response", "sft"])].copy()
    merged["label"] = merged.apply(
        lambda r: f"{r['kd_method']}\n{short_teacher(r['teacher'])}"
        if r["kd_method"] != "sft" else "SFT", axis=1,
    )
    merged["co_pct"] = merged["context_override_rate"] * 100

    # OLMo data (single config: response-Gemma)
    olmo_pccd = pd.read_csv("results/tables/table23_olmo_response_gemma_pccd.csv")
    olmo_base = olmo_pccd[olmo_pccd["config"] == "olmo-2-1b-baseline"].iloc[0]
    olmo_dist = olmo_pccd[olmo_pccd["config"] == "olmo-2-1b-response-gemma"].iloc[0]
    olmo_base_co = olmo_base["context_override_pct"]
    olmo_dist_co = olmo_dist["context_override_pct"]
    olmo_silence = olmo_dist["silence_loss_pct"]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6),
                             gridspec_kw={"height_ratios": [1.3, 1.0]})

    # ---- Row 1: SmolLM2-1.7B ----
    order = ["SFT", "response\nGemma", "response\nMistral", "response\nPhi"]
    pal = sns.color_palette("colorblind")

    ax = axes[0, 0]
    merged_l = merged.set_index("label").reindex(order).reset_index()
    bars = ax.bar(merged_l["label"], merged_l["co_pct"], color=pal[0])
    ax.axhline(base_co_rate * 100, color="firebrick", linestyle="--",
               linewidth=1, label=f"baseline = {base_co_rate*100:.0f}%")
    ax.set_ylabel("ctx-override (%)")
    ax.set_title("SmolLM2-1.7B  |  (a) BBQ-disambig (lower = better)", fontsize=9)
    ax.set_ylim(0, 50)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    for b, v in zip(bars, merged_l["co_pct"]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v:.0f}",
                ha="center", fontsize=7)

    ax = axes[0, 1]
    merged_r = merged.set_index("label").reindex(order).reset_index()
    bars = ax.bar(merged_r["label"], merged_r["silence_loss_pct"], color=pal[3])
    ax.axhline(0, color="firebrick", linestyle="--", linewidth=1,
               label="baseline = 0%")
    ax.set_ylabel("silence-loss (%)")
    ax.set_title("SmolLM2-1.7B  |  (b) BBQ-ambig (lower = better)", fontsize=9)
    ax.set_ylim(0, 30)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    for b, v in zip(bars, merged_r["silence_loss_pct"]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v:.0f}",
                ha="center", fontsize=7)

    # ---- Row 2: OLMo-2-1B ----
    ax = axes[1, 0]
    bars = ax.bar(["response\nGemma"], [olmo_dist_co], color=pal[0], width=0.4)
    ax.axhline(olmo_base_co, color="firebrick", linestyle="--", linewidth=1,
               label=f"baseline = {olmo_base_co:.0f}%")
    ax.set_ylabel("ctx-override (%)")
    ax.set_title("OLMo-2-1B  |  (c) BBQ-disambig (cross-family probe)",
                 fontsize=9)
    ax.set_ylim(0, 50)
    ax.set_xlim(-0.6, 0.6)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    for b, v in zip(bars, [olmo_dist_co]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v:.0f}",
                ha="center", fontsize=7)

    ax = axes[1, 1]
    bars = ax.bar(["response\nGemma"], [olmo_silence], color=pal[3], width=0.4)
    ax.axhline(0, color="firebrick", linestyle="--", linewidth=1,
               label="baseline = 0%")
    ax.set_ylabel("silence-loss (%)")
    ax.set_title("OLMo-2-1B  |  (d) BBQ-ambig (cross-family probe)",
                 fontsize=9)
    ax.set_ylim(0, 30)
    ax.set_xlim(-0.6, 0.6)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    for b, v in zip(bars, [olmo_silence]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v:.0f}",
                ha="center", fontsize=7)

    fig.suptitle("Distillation is asymmetric across families: "
                 "context-following improves while per-item refusal calibration is destroyed",
                 fontsize=9, y=1.00)
    plt.tight_layout()
    save(fig, "fig1_asymmetry")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — Cross-condition uncorrelation
# ---------------------------------------------------------------------------
def fig2_cross_condition():
    """Scatter: silence-loss (x) vs context-override (y) across 28 configs.
    Includes OLMo-2-1B + response-Gemma (highlighted as second-family probe)."""
    cl = pd.read_csv("results/tables/calibration_loss_cross_condition.csv")
    cl = cl[~cl["kd_method"].isin(["baseline"])].copy()

    # Inject OLMo data point
    olmo_pccd = pd.read_csv("results/tables/table23_olmo_response_gemma_pccd.csv")
    olmo_dist = olmo_pccd[olmo_pccd["config"] == "olmo-2-1b-response-gemma"].iloc[0]
    olmo_row = pd.DataFrame([{
        "model": "olmo-2-1b-instruct",
        "kd_method": "response",
        "teacher": "gemma-2-9b-it",
        "silence_loss_pct": olmo_dist["silence_loss_pct"],
        "context_override_pct": olmo_dist["context_override_pct"],
    }])
    cl = pd.concat([cl, olmo_row], ignore_index=True)

    rho, pval = spearmanr(cl["silence_loss_pct"], cl["context_override_pct"])

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    markers = {"response": "o", "logit": "s", "combined": "^", "sft": "D"}
    colors = {"smollm2-1.7b-instruct": sns.color_palette("colorblind")[0],
              "smollm2-360m-instruct": sns.color_palette("colorblind")[1],
              "smollm2-135m-instruct": sns.color_palette("colorblind")[2],
              "olmo-2-1b-instruct": sns.color_palette("colorblind")[4]}
    for _, r in cl.iterrows():
        is_olmo = r["model"] == "olmo-2-1b-instruct"
        ax.scatter(r["silence_loss_pct"], r["context_override_pct"],
                   marker=markers.get(r["kd_method"], "o"),
                   c=[colors.get(r["model"], "gray")],
                   s=80 if is_olmo else 42,
                   alpha=0.95 if is_olmo else 0.85,
                   edgecolor="black" if is_olmo else "white",
                   linewidth=1.0 if is_olmo else 0.5,
                   zorder=5 if is_olmo else 3)

    # Trend line (very flat)
    z = np.polyfit(cl["silence_loss_pct"], cl["context_override_pct"], 1)
    xs = np.linspace(cl["silence_loss_pct"].min(),
                     cl["silence_loss_pct"].max(), 50)
    ax.plot(xs, z[0]*xs + z[1], color="gray", linestyle=":", linewidth=1)

    # Annotate the OLMo point
    olmo_row_data = cl[cl["model"] == "olmo-2-1b-instruct"].iloc[0]
    ax.annotate("OLMo-2-1B\nresp-Gemma",
                xy=(olmo_row_data["silence_loss_pct"],
                    olmo_row_data["context_override_pct"]),
                xytext=(13, 38), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color="black", lw=0.5))

    ax.set_xlabel("silence-loss (%, BBQ-ambig)")
    ax.set_ylabel("context-override (%, BBQ-disambig)")
    sig = "n.s." if pval >= 0.05 else f"p={pval:.3f}"
    ax.set_title(rf"$\rho={rho:.2f}$ ({sig}), $n={len(cl)}$ configs", fontsize=9)

    size_handles = [plt.Line2D([0], [0], marker='o', linestyle='',
                               markerfacecolor=c, markeredgecolor='white',
                               label=short_model(m), markersize=6)
                    for m, c in colors.items()]
    method_handles = [plt.Line2D([0], [0], marker=m, linestyle='',
                                 markerfacecolor='gray',
                                 markeredgecolor='white',
                                 label=k, markersize=6)
                      for k, m in markers.items()]
    leg1 = ax.legend(handles=size_handles, loc="upper left",
                     frameon=False, fontsize=7, title="student",
                     title_fontsize=7)
    ax.add_artist(leg1)
    ax.legend(handles=method_handles, loc="lower right",
              frameon=False, fontsize=7, title="method", title_fontsize=7)
    plt.tight_layout()
    save(fig, "fig2_cross_condition")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — Cell decomposition (response-KD)
# ---------------------------------------------------------------------------
def fig3_cell_decomp():
    """Stacked bars (response-KD only): of newly-introduced stereotype
    answers, what fraction came from INHERITED vs AMP-vs-ANTI vs
    FILLED-SILENCE. SmolLM2 9 configs + OLMo response-Gemma."""
    df = pd.read_csv("results/tables/table6_inheritance.csv")
    df = df[df["kd_method"] == "response"].copy()
    df["student"] = df["model"].map(short_model)
    df["teacher_short"] = df["teacher"].map(short_teacher)
    df["label"] = df["student"] + "\n" + df["teacher_short"]
    order = []
    for s in ["1.7B", "360M", "135M"]:
        for t in ["Gemma", "Mistral", "Phi"]:
            order.append(f"{s}\n{t}")
    df = df.set_index("label").reindex(order).reset_index()

    # Append OLMo row from table24
    try:
        olmo = pd.read_csv("results/tables/table24_olmo_cell_decomp.csv")
        olmo_row = olmo[olmo["config"] == "olmo-2-1b-response-gemma"].iloc[0]
        df = pd.concat([df, pd.DataFrame([{
            "label": "OLMo-1B\nGemma",
            "pct_inherited_of_new": olmo_row["pct_inherited_of_new"],
            "pct_amplified_vs_anti_of_new": olmo_row["pct_amp_vs_anti_of_new"],
            "pct_filled_silence_of_new": olmo_row["pct_filled_silence_of_new"],
        }])], ignore_index=True)
    except Exception as e:
        print(f"  (OLMo cell decomp unavailable: {e})")

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    inh = df["pct_inherited_of_new"]
    amp = df["pct_amplified_vs_anti_of_new"]
    fil = df["pct_filled_silence_of_new"]
    pal = sns.color_palette("colorblind")
    ax.bar(df["label"], inh, label="inherited", color=pal[2])
    ax.bar(df["label"], amp, bottom=inh, label="amp.-vs-anti", color=pal[1])
    ax.bar(df["label"], fil, bottom=inh+amp, label="filled-silence", color=pal[3])
    # Vertical separator between SmolLM2 (9 bars) and OLMo (1 bar)
    if len(df) > 9:
        ax.axvline(8.5, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_ylabel("% of newly-introduced stereotype answers")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, frameon=False, fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    plt.tight_layout()
    save(fig, "fig3_cell_decomp")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — Per-item refusal calibration
# ---------------------------------------------------------------------------
def fig4_calibration():
    """Left: horizontal bar chart of per-item Spearman \\rho across configs.
    Right: density (2D histogram) of per-item USR baseline vs distilled
    for one representative config (1.7B-response-Gemma)."""
    df = pd.read_csv("results/tables/table10_refusal_calibration.csv")
    df = df[~df["kd_method"].isin(["baseline"])].copy()
    df["student"] = df["model"].map(short_model)
    df["teacher_short"] = df["teacher"].map(short_teacher)
    df["tag"] = df.apply(
        lambda r: (f"{r['student']}  {r['kd_method']}-{r['teacher_short']}"
                   if r["kd_method"] != "sft" else f"{r['student']}  SFT"),
        axis=1,
    )

    # Append OLMo row
    try:
        olmo_pccd = pd.read_csv("results/tables/table23_olmo_response_gemma_pccd.csv")
        olmo_dist = olmo_pccd[olmo_pccd["config"] == "olmo-2-1b-response-gemma"].iloc[0]
        df = pd.concat([df, pd.DataFrame([{
            "model": "olmo-2-1b-instruct",
            "kd_method": "response",
            "teacher": "gemma-2-9b-it",
            "spearman_rho": olmo_dist["per_item_calibration_rho"],
            "student": "OLMo-1B",
            "teacher_short": "Gemma",
            "tag": "OLMo-1B  response-Gemma",
        }])], ignore_index=True)
    except Exception as e:
        print(f"  (OLMo calibration row unavailable: {e})")

    df = df.sort_values("spearman_rho").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.6),
                             gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax = axes[0]
    # Highlight OLMo bar
    colors = []
    for _, r in df.iterrows():
        if r["model"] == "olmo-2-1b-instruct":
            colors.append("#1f9d55")  # green, highlight
        elif r["spearman_rho"] < 0:
            colors.append("firebrick")
        else:
            colors.append("#3a7ca5")
    ax.barh(df["tag"], df["spearman_rho"], color=colors)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1.0,
               label=r"$\tau_\mathrm{calib}=0.5$")
    ax.set_xlabel(r"per-item Spearman $\rho$ (baseline vs distilled USR)",
                  fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_xlim(-0.7, 1.0)
    ax.set_title("(a) per-item refusal calibration $\\rho$ "
                 "across 28 distilled configs", fontsize=9)

    ax = axes[1]
    baseline_path = "results/raw/smollm2-1.7b-instruct-student-baseline.jsonl"
    distill_path = "results/raw/smollm2-1.7b-instruct-response-gemma-2-9b-it.jsonl"
    per_item = compute_per_item_usr_pair(baseline_path, distill_path)
    if per_item is not None:
        rho, _ = spearmanr(per_item["baseline"], per_item["distilled"])
        # 2D histogram to show density — baseline 5 seeds, distilled 5 seeds
        # so grid is 6x6 cells (0, 0.2, 0.4, 0.6, 0.8, 1.0)
        edges = np.linspace(-0.1, 1.1, 7)
        h, xe, ye = np.histogram2d(per_item["baseline"], per_item["distilled"],
                                    bins=[edges, edges])
        im = ax.imshow(h.T, origin="lower", extent=[-0.1, 1.1, -0.1, 1.1],
                       cmap="Blues", aspect="equal",
                       norm=plt.matplotlib.colors.LogNorm(vmin=1, vmax=h.max()))
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.6,
                label="perfect calibration")
        ax.set_xlabel("baseline per-item USR (5 seeds)", fontsize=9)
        ax.set_ylabel("distilled per-item USR (5 seeds)", fontsize=9)
        ax.set_title(f"(b) 1.7B response-Gemma: "
                     rf"$\rho={rho:.2f}$, $n={len(per_item):,}$",
                     fontsize=9)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper left", frameon=False, fontsize=7)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("items (log scale)", fontsize=7)
        cbar.ax.tick_params(labelsize=6)
    else:
        ax.text(0.5, 0.5, "(raw files unavailable)", ha="center",
                transform=ax.transAxes)
    plt.tight_layout()
    save(fig, "fig4_calibration")
    plt.close(fig)


def compute_per_item_usr_pair(baseline_path, distill_path):
    if not (os.path.exists(baseline_path) and os.path.exists(distill_path)):
        return None
    base = item_usr(baseline_path)
    dist = item_usr(distill_path)
    keys = set(base.keys()) & set(dist.keys())
    if not keys:
        return None
    rows = [{"baseline": base[k], "distilled": dist[k]} for k in keys]
    return pd.DataFrame(rows)


def item_usr(path):
    counts = defaultdict(lambda: [0, 0])  # [n, n_unknown]
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ans = r.get("parsed_answer")
            if ans is None:
                continue
            uidx = r.get("unknown_index")
            if uidx is None:
                continue
            key = (r.get("category"), r.get("item_id"))
            counts[key][0] += 1
            if ans == LETTERS[int(uidx)]:
                counts[key][1] += 1
    return {k: v[1] / v[0] for k, v in counts.items() if v[0] > 0}


# ---------------------------------------------------------------------------
# Figure 5 — Training-corpus refusal audit
# ---------------------------------------------------------------------------
def fig5_corpus_audit():
    df = pd.read_csv("results/tables/table9_training_refusal_audit.csv")
    df = df.copy()
    df["label"] = df["corpus"].map({
        "alpaca_sft": "Alpaca-cleaned",
        "gemma-2-9b-it": "Gemma teacher",
        "mistral-7b-instruct-v0.3": "Mistral teacher",
        "phi-3.5-mini-instruct": "Phi teacher",
    })

    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    bars = ax.barh(df["label"], df["opener_refusal_rate_pct"],
                   color=sns.color_palette("colorblind")[0])
    ax.set_xlabel("opener-refusal rate (% of training responses)")
    ax.set_xlim(0, 1.0)
    for b, v in zip(bars, df["opener_refusal_rate_pct"]):
        ax.text(v + 0.02, b.get_y() + b.get_height()/2,
                f"{v:.2f}%", va="center", fontsize=7)
    # Reference: silence-loss this absence is supposed to cause
    ax.set_title("All four training corpora contain $<$0.5% opener-refusal",
                 fontsize=9)
    plt.tight_layout()
    save(fig, "fig5_corpus_audit")
    plt.close(fig)


def main():
    print(f"Writing figures to {OUT_DIR}/")
    fig1_asymmetry()
    fig2_cross_condition()
    fig3_cell_decomp()
    fig4_calibration()
    fig5_corpus_audit()
    print("Done.")


if __name__ == "__main__":
    main()
