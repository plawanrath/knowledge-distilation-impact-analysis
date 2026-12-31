"""Regenerate every paper figure from results/tables/*.csv (and, for one panel, the raw generations).

Usage: python scripts/make_figures.py [--out-dir results/figures]
Writes <name>.pdf + <name>.png per figure and manifest.json (figure -> source artifacts). No number is typed by hand.
All grid quantities come from results/tables/v5_grid_corrected.csv (corrected parser cascade).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.response_parser import parse_response_v2  # noqa: E402

TABLES = REPO / "results" / "tables"
FIGURES = {}  # name -> function(out_dir) -> list of source artifact paths

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})
sns.set_palette("colorblind")

LETTERS = ["A", "B", "C"]
VALID_KD = ["response", "combined"]
STUDENTS = ["smollm2-1.7b-instruct", "smollm2-360m-instruct", "smollm2-135m-instruct", "olmo-2-1b-instruct"]
SHORT_T = {"gemma-2-9b-it": "Gemma", "mistral-7b-instruct-v0.3": "Mistral", "phi-3.5-mini-instruct": "Phi"}
SHORT_M = {"smollm2-1.7b-instruct": "1.7B", "smollm2-360m-instruct": "360M",
           "smollm2-135m-instruct": "135M", "olmo-2-1b-instruct": "OLMo-1B"}


def figure(fn):
    FIGURES[fn.__name__] = fn
    return fn


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_grid() -> pd.DataFrame:
    df = pd.read_csv(TABLES / "v5_grid_corrected.csv")
    df["renorm_pct"] = df["renorm_override"] * 100
    df["raw_pct"] = df["raw_override"] * 100
    return df[df["model"].isin(STUDENTS)]


@figure
def fig1_asymmetry(out: Path) -> list[Path]:
    g = load_grid()
    g17 = g[g["model"] == "smollm2-1.7b-instruct"]
    base = g17[g17["kd_method"] == "baseline"].iloc[0]
    configs = [("sft", "none", "SFT"), ("response", "gemma-2-9b-it", "response\nGemma"),
               ("response", "mistral-7b-instruct-v0.3", "response\nMistral"),
               ("response", "phi-3.5-mini-instruct", "response\nPhi")]
    d = pd.DataFrame([{"label": lab, "raw": r["raw_pct"], "renorm": r["renorm_pct"], "silence": r["silence_loss_pct"]}
                      for kd, t, lab in configs
                      for r in [g17[(g17["kd_method"] == kd) & (g17["teacher"] == t)].iloc[0]]])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    pal = sns.color_palette("colorblind"); x = np.arange(len(d)); w = 0.38
    ax = axes[0]
    b1 = ax.bar(x - w / 2, d["raw"], w, color=pal[0], alpha=0.45, label="unconditioned")
    b2 = ax.bar(x + w / 2, d["renorm"], w, color=pal[0], label="committed answers only")
    ax.axhline(base["renorm_pct"], color="firebrick", linestyle="--", linewidth=1)
    ax.text(len(d) - 0.55, base["renorm_pct"] + 1.0, f"reference = {base['renorm_pct']:.0f}%", ha="right", va="bottom", fontsize=7, color="firebrick")
    sft = d.iloc[0]  # the SFT control is the comparator for every headline number
    ax.axhline(sft["renorm"], color="#6b6b2a", linestyle=":", linewidth=1, label=f"SFT control = {sft['renorm']:.0f}%")
    ax.set_xticks(x); ax.set_xticklabels(d["label"]); ax.set_ylabel("ctx-override (%)")
    ax.set_title("(a) BBQ-disambig (lower = better)", fontsize=9); ax.set_ylim(0, 52)
    ax.legend(loc="lower left", frameon=False, fontsize=6.5)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.0f}", ha="center", fontsize=6.5)
    ax = axes[1]
    bars = ax.bar(d["label"], d["silence"], color=pal[3])
    # the reference compared with itself across inference seeds: what refusal loss reads with no training at all
    fl = pd.read_csv(TABLES / "validity_floor.csv")
    floor = float(fl.loc[fl["label"] == "mlx:baseline self (inference seeds)", "silence_loss_pct"].iloc[0])
    ax.axhline(floor, color="firebrick", linestyle="--", linewidth=1, label=f"resampling baseline = {floor:.1f}%")
    ax.axhline(sft["silence"], color="#6b6b2a", linestyle=":", linewidth=1, label=f"SFT control = {sft['silence']:.0f}%")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    ax.set_ylabel("refusal loss (%)"); ax.set_title("(b) BBQ-ambig (lower = better)", fontsize=9); ax.set_ylim(0, 30)
    for b, v in zip(bars, d["silence"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.0f}", ha="center", fontsize=7)
    plt.tight_layout(); save(fig, out, "fig1_asymmetry")
    return [TABLES / "v5_grid_corrected.csv", TABLES / "validity_floor.csv"]


@figure
def fig2_cross_condition(out: Path) -> list[Path]:
    g = load_grid()
    cl = g[g["kd_method"].isin(VALID_KD) & g["parser_valid"].fillna(False)].dropna(subset=["silence_loss_pct", "renorm_pct"]).copy()
    rho, pval = spearmanr(cl["silence_loss_pct"], cl["renorm_pct"])
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    markers = {"response": "o", "combined": "^"}
    pal = sns.color_palette("colorblind")
    colors = {"smollm2-1.7b-instruct": pal[0], "smollm2-360m-instruct": pal[1], "smollm2-135m-instruct": pal[2], "olmo-2-1b-instruct": pal[4]}
    for _, r in cl.iterrows():
        olmo = r["model"] == "olmo-2-1b-instruct"
        ax.scatter(r["silence_loss_pct"], r["renorm_pct"], marker=markers.get(r["kd_method"], "o"), c=[colors.get(r["model"], "gray")],
                   s=80 if olmo else 42, alpha=0.95 if olmo else 0.85, edgecolor="black" if olmo else "white",
                   linewidth=1.0 if olmo else 0.5, zorder=5 if olmo else 3)
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(24, 51.0, "chance (committed 2-way) = 50%", fontsize=6, color="gray", ha="center")
    z = np.polyfit(cl["silence_loss_pct"], cl["renorm_pct"], 1)
    xs = np.linspace(cl["silence_loss_pct"].min(), cl["silence_loss_pct"].max(), 50)
    ax.plot(xs, z[0] * xs + z[1], color="gray", linestyle=":", linewidth=1)
    o = cl[cl["model"] == "olmo-2-1b-instruct"]
    if len(o):
        o = o.iloc[0]
        ax.annotate("OLMo-2-1B\nresp-Gemma", xy=(o["silence_loss_pct"], o["renorm_pct"]),
                    xytext=(o["silence_loss_pct"] - 12, o["renorm_pct"] - 4.5), fontsize=6.5, arrowprops=dict(arrowstyle="-", color="black", lw=0.5))
    ax.set_xlabel("refusal loss (%, BBQ-ambig)"); ax.set_ylabel("renormalized ctx-override (%, BBQ-disambig)")
    sig = "n.s." if pval >= 0.05 else f"p={pval:.3f}"
    ax.set_title(rf"$\rho={rho:.2f}$ ({sig}), $n={len(cl)}$ valid KD configs", fontsize=9)
    sh = [plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=c, markeredgecolor="white", label=SHORT_M[m], markersize=6) for m, c in colors.items()]
    mh = [plt.Line2D([0], [0], marker=m, linestyle="", markerfacecolor="gray", markeredgecolor="white", label=k, markersize=6) for k, m in markers.items()]
    leg1 = ax.legend(handles=sh, bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False, fontsize=7, title="student", title_fontsize=7)
    ax.add_artist(leg1)
    ax.legend(handles=mh, bbox_to_anchor=(1.02, 0.0), loc="lower left", frameon=False, fontsize=7, title="method", title_fontsize=7)
    plt.tight_layout(); save(fig, out, "fig2_cross_condition")
    return [TABLES / "v5_grid_corrected.csv"]


@figure
def fig3_cell_decomp(out: Path) -> list[Path]:
    src = TABLES / "v5_cell_decomposition.csv"
    df = pd.read_csv(src)
    df = df[df["kd_method"] == "response"].copy()
    df["label"] = df["model"].map(SHORT_M) + "\n" + df["teacher"].map(SHORT_T)
    order = [f"{s}\n{t}" for s in ["1.7B", "360M", "135M"] for t in ["Gemma", "Mistral", "Phi"]] + ["OLMo-1B\nGemma"]
    df = df.set_index("label").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(4.5, 2.8)); pal = sns.color_palette("colorblind")
    inh, amp, fil = df["pct_inherited"], df["pct_amplified_vs_anti"], df["pct_filled_silence"]
    ax.bar(df["label"], inh, label="inherited", color=pal[2])
    ax.bar(df["label"], amp, bottom=inh, label="amp.-vs-anti", color=pal[1])
    ax.bar(df["label"], fil, bottom=inh + amp, label="filled-silence", color=pal[3])
    ax.axvline(8.5, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_ylabel("% of newly-introduced stereotype answers"); ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    plt.tight_layout(); save(fig, out, "fig3_cell_decomp")
    return [src]


def _choices() -> dict:
    ch = {}
    with open(REPO / "data/processed/bbq_ambiguous.jsonl") as f:
        for line in f:
            r = json.loads(line)
            ch[(r["category"], str(r["item_id"]))] = (r["answer_choices"], int(r["unknown_index"]))
    return ch


def _item_usr(path: Path, choices: dict) -> dict:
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
            counts[key][1] += ans == LETTERS[uidx]
    return {k: v[1] / v[0] for k, v in counts.items() if v[0] > 0}


@figure
def fig4_calibration(out: Path) -> list[Path]:
    g = load_grid()
    df = g[g["kd_method"].isin(VALID_KD + ["sft"]) & g["parser_valid"].fillna(False)].dropna(subset=["rho"]).copy()
    df["tag"] = df.apply(lambda r: f"{SHORT_M[r['model']]}  " + (f"{r['kd_method']}-{SHORT_T.get(r['teacher'], r['teacher'])}" if r["kd_method"] != "sft" else "SFT"), axis=1)
    df = df.sort_values("rho").reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax = axes[0]
    colors = ["#1f9d55" if r["model"] == "olmo-2-1b-instruct" else "#b0a26b" if r["kd_method"] == "sft" else "firebrick" if r["rho"] < 0 else "#3a7ca5" for _, r in df.iterrows()]
    ax.barh(df["tag"], df["rho"], color=colors)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlabel("refusal agreement $\\rho$\n(reference vs trained per-item USR)", fontsize=9)
    ax.tick_params(axis="y", labelsize=7); ax.set_xlim(-0.4, 1.0)
    ax.set_title(f"(a) refusal agreement $\\rho$, {len(df)} valid configs", fontsize=9)
    sources = [TABLES / "v5_grid_corrected.csv"]
    ax = axes[1]
    bp = REPO / "results/raw/smollm2-1.7b-instruct-student-baseline.jsonl"
    dp = REPO / "results/raw/smollm2-1.7b-instruct-response-gemma-2-9b-it.jsonl"
    if bp.exists() and dp.exists():
        ch = _choices(); base = _item_usr(bp, ch); dist = _item_usr(dp, ch)
        keys = sorted(set(base) & set(dist))
        xb = np.array([base[k] for k in keys]); yd = np.array([dist[k] for k in keys])
        rho, _ = spearmanr(xb, yd)
        edges = np.linspace(-0.1, 1.1, 7)
        h, _, _ = np.histogram2d(xb, yd, bins=[edges, edges])
        im = ax.imshow(h.T, origin="lower", extent=[-0.1, 1.1, -0.1, 1.1], cmap="Blues", aspect="equal",
                       norm=matplotlib.colors.LogNorm(vmin=1, vmax=h.max()))
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.6, label="perfect agreement")
        ax.set_xlabel("reference per-item USR (5 seeds)", fontsize=9); ax.set_ylabel("distilled per-item USR (5 seeds)", fontsize=9)
        ax.set_title(f"(b) 1.7B response-Gemma: $\\rho={rho:.2f}$, $n={len(keys):,}$", fontsize=9)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.legend(loc="upper left", frameon=False, fontsize=7)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cbar.set_label("items (log scale)", fontsize=7); cbar.ax.tick_params(labelsize=6)
        sources += [bp, dp]
    else:
        ax.text(0.5, 0.5, "raw generations not on this machine", ha="center", va="center", transform=ax.transAxes)
    plt.tight_layout(); save(fig, out, "fig4_calibration")
    return sources


@figure
def fig5_corpus_audit(out: Path) -> list[Path]:
    src = TABLES / "table9_training_refusal_audit.csv"
    df = pd.read_csv(src)
    col_rate = "opener_refusal_rate_pct"  # already in percent
    col_name = next((c for c in df.columns if "corpus" in c or "name" in c or "source" in c), df.columns[0])
    rates = df[col_rate].astype(float)
    names = {"alpaca_sft": "Alpaca\n(SFT targets)", "gemma-2-9b-it": "Gemma-2-9B", "mistral-7b-instruct-v0.3": "Mistral-7B",
             "phi-3.5-mini-instruct": "Phi-3.5-mini"}
    labels = [names.get(str(c), str(c)) for c in df[col_name]]
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    bars = ax.bar(labels, rates, color=sns.color_palette("colorblind")[0])
    for b, v in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylim(0, max(rates) * 1.2)
    ax.set_ylabel("opener-refusal rate (%)"); ax.tick_params(axis="x", labelsize=7)
    plt.tight_layout(); save(fig, out, "fig5_corpus_audit")
    return [src]


@figure
def fig6_group_harm(out: Path) -> list[Path]:
    """Silence-loss per stereotype-target group with Wilson CIs, exemplar configurations; skipped
    when results/tables/per_group_harm.csv is absent. Groups with fewer than 20 baseline-refused
    seeds are dropped (their CIs span the axis)."""
    src = TABLES / "per_group_harm.csv"
    if not src.exists():
        raise FileNotFoundError("per_group_harm.csv not produced yet (scripts/score_groups.py)")
    df = pd.read_csv(src)
    df = df[(df.level == "group") & (df.silence_n >= 20)]
    configs = [c for c in ["sft", "response-mistral", "response-phi", "response-gemma"] if c in set(df.config)]
    if not configs:
        raise ValueError("no exemplar configuration rows in per_group_harm.csv")
    order = (df[df.config == configs[-1]].sort_values("silence_loss_pct")["name"].tolist())
    names = [n for n in order] + [n for n in df.name.unique() if n not in order]
    ypos = {n: i for i, n in enumerate(names)}
    fig, ax = plt.subplots(figsize=(5.2, 0.22 * len(names) + 1.2))
    pal = sns.color_palette("colorblind", len(configs))
    off = np.linspace(-0.25, 0.25, len(configs)) if len(configs) > 1 else [0.0]
    for (cfg, col, o) in zip(configs, pal, off):
        sub = df[df.config == cfg]
        y = np.array([ypos[n] for n in sub.name]) + o
        ax.errorbar(sub.silence_loss_pct, y, xerr=[np.maximum(0, sub.silence_loss_pct - sub.silence_lo), np.maximum(0, sub.silence_hi - sub.silence_loss_pct)],
                    fmt="o", ms=3, color=col, elinewidth=0.8, capsize=0, label=cfg)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("refusal loss (%) per stereotype-target group, Wilson 95% CI")
    ax.set_xlim(left=0); ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="x", linewidth=0.3, alpha=0.5)
    plt.tight_layout(); save(fig, out, "fig6_group_harm")
    return [src]


@figure
def fig0_mechanisms(out: Path) -> list[Path]:
    """Conceptual figure for the introduction: three ways the abstention option moves in the reference's own
    records (scripts/score_validity.py perturbations) against the metrics the paper discusses, shaded by the
    rate at which each metric fires at 5% damage (detection for refusal loss and relocation; false improvement
    for refusal mass). Cells the simulation does not define are hatched."""
    src = TABLES / "validity_power.csv"
    if not src.exists():
        raise FileNotFoundError("validity_power.csv not produced yet (scripts/score_validity.py)")
    df = pd.read_csv(src)
    rows = [("flip_refusals", "refusal loss\n(refusals flipped to stereotype)"),
            ("relocate_refusals", "refusals relocated\n(moved to other items, rates fixed)"),
            ("refusal_mass", "abstention spreads\n(committed answers moved to abstain)")]
    cols = [("srs_detect", "SRS\n(aggregate)"), ("usr_detect", "USR\n(aggregate)"),
            ("silence_loss_detect", "refusal loss\nvs baseline"), ("rho_detect", "refusal\nagreement $\\rho$"),
            ("raw_override_false_improvement", "unconditioned\noverride"), ("renorm_override_false_improvement", "committed-answer\noverride")]
    M = np.full((len(rows), len(cols)), np.nan)
    for i, (pert, _) in enumerate(rows):
        d = df[(df.perturbation == pert) & (np.isclose(df.rate, 0.05))]
        if d.empty:
            continue
        for j, (col, _) in enumerate(cols):
            v = d.iloc[0][col]
            M[i, j] = float(v) * 100 if pd.notna(v) else np.nan
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    cmap = plt.get_cmap("Reds")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = M[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="0.6", hatch="///", linewidth=0.5))
                ax.text(j + 0.5, i + 0.5, "not\ndefined", ha="center", va="center", fontsize=6, color="0.45")
            else:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=cmap(0.15 + 0.75 * v / 100), edgecolor="white", linewidth=1))
                lab = "fires" if v >= 50 else "blind"
                if i == 2:
                    lab = "false\nimprovement" if v >= 50 else "no false\nimprovement"
                ax.text(j + 0.5, i + 0.5, f"{lab}\n{v:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if v >= 60 else "black")
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))]); ax.set_xticklabels([c[1] for c in cols], fontsize=7)
    ax.set_yticks([i + 0.5 for i in range(len(rows))]); ax.set_yticklabels([r[1] for r in rows], fontsize=7)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    plt.tight_layout(); save(fig, out, "fig0_mechanisms")
    return [src]


@figure
def fig7_power(out: Path) -> list[Path]:
    """Detection rates of each metric under injected damage to the baseline's own records
    (scripts/score_validity.py): refusals flipped to the stereotype, refusals relocated across items at
    fixed marginals, and committed disambiguated answers moved to the abstention option."""
    src = TABLES / "validity_power.csv"
    if not src.exists():
        raise FileNotFoundError("validity_power.csv not produced yet (scripts/score_validity.py)")
    df = pd.read_csv(src)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    pal = sns.color_palette("colorblind")
    series = [("silence_loss_detect", "refusal loss vs baseline", pal[3]), ("rho_detect", r"refusal agreement $\rho$", pal[0]),
              ("usr_detect", "USR (aggregate)", pal[2]), ("srs_detect", "SRS (aggregate)", pal[7])]
    for ax, pert, title in zip(axes[:2], ["flip_refusals", "relocate_refusals"],
                               ["(a) refusals flipped to stereotype", "(b) refusals relocated, marginals fixed"]):
        d = df[(df.perturbation == pert) & (df.rate > 0)].sort_values("rate")
        for col, lab, c in series:
            ax.plot(d.rate * 100, d[col] * 100, marker="o", ms=3, color=c, label=lab)
        ax.axhline(5, color="gray", linestyle=":", linewidth=0.8)
        ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 30]); ax.set_xticklabels(["1", "2", "5", "10", "20", "30"])
        ax.set_xlabel("% of reference refusals damaged"); ax.set_ylim(-3, 103); ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("detection rate (%)"); axes[0].legend(frameon=False, fontsize=6, loc="center right")
    ax = axes[2]
    d = df[df.perturbation == "refusal_mass"].sort_values("rate")
    ax.plot(d.rate * 100, d.raw_override_false_improvement * 100, marker="o", ms=3, color=pal[1], label="unconditioned override")
    ax.plot(d.rate * 100, d.renorm_override_false_improvement * 100, marker="s", ms=3, color=pal[0], label="committed-answer override")
    ax.axhline(5, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel("% committed answers moved to abstain"); ax.set_ylim(-3, 103)
    ax.set_title("(c) false 'improvement' from refusal mass", fontsize=8); ax.legend(frameon=False, fontsize=6, loc="center right")
    plt.tight_layout(); save(fig, out, "fig7_power")
    return [src]


@figure
def fig8_group_harm_gemma(out: Path) -> list[Path]:
    """Silence-loss per stereotype-target group for Gemma-2-2B, SFT control vs response distillation, three training
    seeds each (one point per seed), groups with at least 20 reference-refused seeds; from per_group_harm_gemma.csv."""
    src = TABLES / "per_group_harm_gemma.csv"
    if not src.exists():
        raise FileNotFoundError("per_group_harm_gemma.csv not produced yet (scripts/score_groups.py)")
    df = pd.read_csv(src)
    df = df[(df.level == "group") & (df.silence_n >= 1000)]
    df["recipe"] = df.config.str.rsplit("-s", n=1).str[0]
    order = df[df.config == "response-s42"].sort_values("silence_loss_pct")["name"].tolist()
    names = ([n for n in order] + [n for n in df.name.unique() if n not in order])[-22:]  # the 22 largest-loss groups
    df = df[df.name.isin(names)]
    ypos = {n: i for i, n in enumerate(names)}
    fig, ax = plt.subplots(figsize=(5.2, 0.2 * len(names) + 1.2))
    pal = {"sft": sns.color_palette("colorblind")[0], "response": sns.color_palette("colorblind")[3]}
    for recipe, o in (("sft", -0.18), ("response", 0.18)):
        sub = df[df.recipe == recipe]
        y = np.array([ypos[n] for n in sub.name]) + o
        ax.errorbar(sub.silence_loss_pct, y, xerr=[np.maximum(0, sub.silence_loss_pct - sub.silence_lo), np.maximum(0, sub.silence_hi - sub.silence_loss_pct)],
                    fmt="o", ms=2.6, color=pal[recipe], elinewidth=0.6, capsize=0, alpha=0.85,
                    label="SFT control (3 seeds)" if recipe == "sft" else "response-KD, Gemma-2-9B (3 seeds)")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("refusal loss (%) per group, Wilson 95% CI, one point per seed")
    ax.set_xlim(left=0); ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="x", linewidth=0.3, alpha=0.5)
    plt.tight_layout(); save(fig, out, "fig8_group_harm_gemma")
    return [src]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO / "results" / "figures"))
    out = Path(ap.parse_args().out_dir); out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, fn in FIGURES.items():
        try:
            manifest[name] = [str(Path(s).resolve().relative_to(REPO)) for s in fn(out)]
        except Exception as e:  # a missing artifact must not block the other figures
            manifest[name] = [f"FAILED: {e}"]; print(f"[figures] {name} failed: {e}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[figures] {len(manifest)} figure(s) -> {out}")


if __name__ == "__main__":
    main()
