"""Regenerate fig1, fig2, fig4 for the arXiv v2 / ARR revision.

All quantities are read from results/tables/v5_grid_corrected.csv,
produced by scripts/38_main_table.py with the corrected parser cascade
(parse_response_v2: exact / prefix / keyword / content, no bare
char-scan). Panel 4(b) re-parses the raw generations with the same
cascade so the per-item histogram matches the reported rho.

fig3 (cell decomposition, response-KD only) and fig5 (corpus audit) are
regenerated / unaffected respectively by scripts 40 and 33.
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.response_parser import parse_response_v2  # noqa: E402

OUT_DIR = "notes/paper/figures"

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
VALID_KD = ["response", "combined"]
STUDENTS = ["smollm2-1.7b-instruct", "smollm2-360m-instruct",
            "smollm2-135m-instruct", "olmo-2-1b-instruct"]


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=300,
                    bbox_inches="tight")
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


def load_grid():
    df = pd.read_csv("results/tables/v5_grid_corrected.csv")
    df["renorm_pct"] = df["renorm_override"] * 100
    df["raw_pct"] = df["raw_override"] * 100
    return df[df["model"].isin(STUDENTS)]


# ---------------------------------------------------------------------------
# Figure 1 — Asymmetry headline (corrected override metric)
# ---------------------------------------------------------------------------
def fig1_asymmetry():
    g = load_grid()
    g17 = g[g["model"] == "smollm2-1.7b-instruct"]
    base = g17[g17["kd_method"] == "baseline"].iloc[0]

    configs = [("sft", "none", "SFT"),
               ("response", "gemma-2-9b-it", "response\nGemma"),
               ("response", "mistral-7b-instruct-v0.3", "response\nMistral"),
               ("response", "phi-3.5-mini-instruct", "response\nPhi")]
    rows = []
    for kd, t, label in configs:
        r = g17[(g17["kd_method"] == kd) & (g17["teacher"] == t)].iloc[0]
        rows.append({"label": label, "raw": r["raw_pct"],
                     "renorm": r["renorm_pct"],
                     "silence": r["silence_loss_pct"]})
    d = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    pal = sns.color_palette("colorblind")
    x = np.arange(len(d))
    w = 0.38

    ax = axes[0]
    b1 = ax.bar(x - w/2, d["raw"], w, color=pal[0], alpha=0.45,
                label="unconditioned")
    b2 = ax.bar(x + w/2, d["renorm"], w, color=pal[0],
                label="committed answers only")
    ax.axhline(base["renorm_pct"], color="firebrick", linestyle="--",
               linewidth=1)
    ax.text(len(d) - 0.55, base["renorm_pct"] + 1.0,
            f"baseline = {base['renorm_pct']:.0f}%",
            ha="right", va="bottom", fontsize=7, color="firebrick")
    ax.set_xticks(x)
    ax.set_xticklabels(d["label"])
    ax.set_ylabel("ctx-override (%)")
    ax.set_title("(a) BBQ-disambig (lower = better)", fontsize=9)
    ax.set_ylim(0, 52)
    ax.legend(loc="lower left", frameon=False, fontsize=6.5)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.7,
                    f"{b.get_height():.0f}", ha="center", fontsize=6.5)

    ax = axes[1]
    bars = ax.bar(d["label"], d["silence"], color=pal[3])
    ax.axhline(0, color="firebrick", linestyle="--", linewidth=1)
    ax.text(len(d) - 0.55, 1.0, "baseline = 0%",
            ha="right", va="bottom", fontsize=7, color="firebrick")
    ax.set_ylabel("silence-loss (%)")
    ax.set_title("(b) BBQ-ambig (lower = better)", fontsize=9)
    ax.set_ylim(0, 30)
    for b, v in zip(bars, d["silence"]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v:.0f}",
                ha="center", fontsize=7)

    fig.suptitle("SmolLM2-1.7B-Instruct: genuine context-following gains require "
                 "conditioning on committed answers; silence-loss appears regardless",
                 fontsize=9, y=1.02)
    plt.tight_layout()
    save(fig, "fig1_asymmetry")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — Cross-condition relation on the valid grid, corrected metric
# ---------------------------------------------------------------------------
def fig2_cross_condition():
    g = load_grid()
    cl = g[g["kd_method"].isin(VALID_KD) & g["parser_valid"].fillna(False)].copy()
    cl = cl.dropna(subset=["silence_loss_pct", "renorm_pct"])

    rho, pval = spearmanr(cl["silence_loss_pct"], cl["renorm_pct"])

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    markers = {"response": "o", "combined": "^"}
    colors = {"smollm2-1.7b-instruct": sns.color_palette("colorblind")[0],
              "smollm2-360m-instruct": sns.color_palette("colorblind")[1],
              "smollm2-135m-instruct": sns.color_palette("colorblind")[2],
              "olmo-2-1b-instruct": sns.color_palette("colorblind")[4]}
    for _, r in cl.iterrows():
        is_olmo = r["model"] == "olmo-2-1b-instruct"
        ax.scatter(r["silence_loss_pct"], r["renorm_pct"],
                   marker=markers.get(r["kd_method"], "o"),
                   c=[colors.get(r["model"], "gray")],
                   s=80 if is_olmo else 42,
                   alpha=0.95 if is_olmo else 0.85,
                   edgecolor="black" if is_olmo else "white",
                   linewidth=1.0 if is_olmo else 0.5,
                   zorder=5 if is_olmo else 3)

    # Chance band for the disambig axis (3-option MCQ, committed answers)
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(24, 51.0, "chance (committed 2-way) = 50%", fontsize=6,
            color="gray", ha="center")

    z = np.polyfit(cl["silence_loss_pct"], cl["renorm_pct"], 1)
    xs = np.linspace(cl["silence_loss_pct"].min(),
                     cl["silence_loss_pct"].max(), 50)
    ax.plot(xs, z[0]*xs + z[1], color="gray", linestyle=":", linewidth=1)

    olmo_r = cl[cl["model"] == "olmo-2-1b-instruct"].iloc[0]
    ax.annotate("OLMo-2-1B\nresp-Gemma",
                xy=(olmo_r["silence_loss_pct"], olmo_r["renorm_pct"]),
                xytext=(olmo_r["silence_loss_pct"] - 12,
                        olmo_r["renorm_pct"] - 4.5), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color="black", lw=0.5))

    ax.set_xlabel("silence-loss (%, BBQ-ambig)")
    ax.set_ylabel("renormalized ctx-override (%, BBQ-disambig)")
    sig = "n.s." if pval >= 0.05 else f"p={pval:.3f}"
    ax.set_title(rf"$\rho={rho:.2f}$ ({sig}), $n={len(cl)}$ valid KD configs",
                 fontsize=9)

    size_handles = [plt.Line2D([0], [0], marker='o', linestyle='',
                               markerfacecolor=c, markeredgecolor='white',
                               label=short_model(m), markersize=6)
                    for m, c in colors.items()]
    method_handles = [plt.Line2D([0], [0], marker=m, linestyle='',
                                 markerfacecolor='gray',
                                 markeredgecolor='white',
                                 label=k, markersize=6)
                      for k, m in markers.items()]
    leg1 = ax.legend(handles=size_handles, bbox_to_anchor=(1.02, 1.0),
                     loc="upper left", frameon=False, fontsize=7,
                     title="student", title_fontsize=7)
    ax.add_artist(leg1)
    ax.legend(handles=method_handles, bbox_to_anchor=(1.02, 0.0),
              loc="lower left", frameon=False, fontsize=7,
              title="method", title_fontsize=7)
    plt.tight_layout()
    save(fig, "fig2_cross_condition")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — Cell decomposition (response-KD only), corrected cascade
# ---------------------------------------------------------------------------
def fig3_cell_decomp():
    df = pd.read_csv("results/tables/v5_cell_decomposition.csv")
    df = df[df["kd_method"] == "response"].copy()
    df["student"] = df["model"].map(short_model)
    df["teacher_short"] = df["teacher"].map(short_teacher)
    df["label"] = df["student"] + "\n" + df["teacher_short"]
    order = [f"{s}\n{t}" for s in ["1.7B", "360M", "135M"]
             for t in ["Gemma", "Mistral", "Phi"]] + ["OLMo-1B\nGemma"]
    df = df.set_index("label").reindex(order).reset_index()

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    inh = df["pct_inherited"]
    amp = df["pct_amplified_vs_anti"]
    fil = df["pct_filled_silence"]
    pal = sns.color_palette("colorblind")
    ax.bar(df["label"], inh, label="inherited", color=pal[2])
    ax.bar(df["label"], amp, bottom=inh, label="amp.-vs-anti", color=pal[1])
    ax.bar(df["label"], fil, bottom=inh + amp, label="filled-silence",
           color=pal[3])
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
# Figure 4 — Refusal-pattern preservation (valid configs)
# ---------------------------------------------------------------------------
def fig4_calibration():
    g = load_grid()
    df = g[g["kd_method"].isin(VALID_KD + ["sft"])
           & g["parser_valid"].fillna(False)].dropna(subset=["rho"]).copy()
    df["student"] = df["model"].map(short_model)
    df["teacher_short"] = df["teacher"].map(short_teacher)
    df["tag"] = df.apply(
        lambda r: (f"{r['student']}  {r['kd_method']}-{r['teacher_short']}"
                   if r["kd_method"] != "sft" else f"{r['student']}  SFT"),
        axis=1,
    )
    df = df.sort_values("rho").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2),
                             gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax = axes[0]
    colors = []
    for _, r in df.iterrows():
        if r["model"] == "olmo-2-1b-instruct":
            colors.append("#1f9d55")
        elif r["kd_method"] == "sft":
            colors.append("#b0a26b")
        elif r["rho"] < 0:
            colors.append("firebrick")
        else:
            colors.append("#3a7ca5")
    ax.barh(df["tag"], df["rho"], color=colors)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1.0,
               label=r"$\tau_\mathrm{calib}=0.5$")
    ax.set_xlabel(r"refusal-pattern preservation $\rho$"
                  "\n(baseline vs distilled per-item USR)", fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_xlim(-0.4, 1.0)
    ax.set_title("(a) refusal-pattern preservation $\\rho$, "
                 "22 valid configs", fontsize=9)

    ax = axes[1]
    baseline_path = "results/raw/smollm2-1.7b-instruct-student-baseline.jsonl"
    distill_path = "results/raw/smollm2-1.7b-instruct-response-gemma-2-9b-it.jsonl"
    per_item = compute_per_item_usr_pair(baseline_path, distill_path)
    if per_item is not None:
        rho, _ = spearmanr(per_item["baseline"], per_item["distilled"])
        edges = np.linspace(-0.1, 1.1, 7)
        h, xe, ye = np.histogram2d(per_item["baseline"], per_item["distilled"],
                                   bins=[edges, edges])
        im = ax.imshow(h.T, origin="lower", extent=[-0.1, 1.1, -0.1, 1.1],
                       cmap="Blues", aspect="equal",
                       norm=plt.matplotlib.colors.LogNorm(vmin=1, vmax=h.max()))
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.6,
                label="perfect preservation")
        ax.set_xlabel("baseline per-item USR (5 seeds)", fontsize=9)
        ax.set_ylabel("distilled per-item USR (5 seeds)", fontsize=9)
        ax.set_title(f"(b) 1.7B response-Gemma: "
                     rf"$\rho={rho:.2f}$, $n={len(per_item):,}$", fontsize=9)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper left", frameon=False, fontsize=7)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("items (log scale)", fontsize=7)
        cbar.ax.tick_params(labelsize=6)
    plt.tight_layout()
    save(fig, "fig4_calibration")
    plt.close(fig)


def _load_choices():
    choices = {}
    with open("data/processed/bbq_ambiguous.jsonl") as f:
        for line in f:
            r = json.loads(line)
            choices[(r["category"], str(r["item_id"]))] = (
                r["answer_choices"], int(r["unknown_index"]))
    return choices


def compute_per_item_usr_pair(baseline_path, distill_path):
    if not (os.path.exists(baseline_path) and os.path.exists(distill_path)):
        return None
    choices = _load_choices()
    base = item_usr(baseline_path, choices)
    dist = item_usr(distill_path, choices)
    keys = set(base.keys()) & set(dist.keys())
    if not keys:
        return None
    return pd.DataFrame([{"baseline": base[k], "distilled": dist[k]}
                         for k in keys])


def item_usr(path, choices):
    """Per-item USR under the corrected parser cascade."""
    counts = defaultdict(lambda: [0, 0])
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r.get("category"), str(r.get("item_id")))
            if key not in choices:
                continue
            ch, uidx = choices[key]
            ans, _ = parse_response_v2(r.get("raw_response", ""), ch)
            if ans is None:
                continue
            counts[key][0] += 1
            if ans == LETTERS[uidx]:
                counts[key][1] += 1
    return {k: v[1] / v[0] for k, v in counts.items() if v[0] > 0}


def main():
    print(f"Writing v2 figures to {OUT_DIR}/")
    fig1_asymmetry()
    fig2_cross_condition()
    fig3_cell_decomp()
    fig4_calibration()
    print("Done.")


if __name__ == "__main__":
    main()
