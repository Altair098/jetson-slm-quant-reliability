import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

QUANTS = ["F16", "Q8_0", "Q6_K", "Q5_0", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]
NAMES = {"arc": "ARC-Challenge", "csqa": "CommonsenseQA", "mmlu": "MMLU (5 subjects)",
         "boolq": "BoolQ"}
SMALL, LARGE = "qwen2.5-0.5b", "qwen2.5-1.5b"
BLUE, ORANGE, GREY, LIGHT = "#1f5fa8", "#d9822b", "#8c8c8c", "#c8c8c8"
DATASET_COLORS = {"arc": "#1f5fa8", "csqa": "#d9822b", "mmlu": "#6a8f3a"}
MODEL_COLORS = {SMALL: "#d9822b", LARGE: "#1f5fa8"}
MODEL_NAMES = {SMALL: "Qwen2.5-0.5B", LARGE: "Qwen2.5-1.5B"}


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def letter(ax, text):
    ax.text(-0.16, 1.04, text, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def ordered(df):
    df = df[df["quant"].isin(QUANTS)].copy()
    df["pos"] = df["quant"].map(QUANTS.index)
    return df.sort_values("pos")


def calibration(tables, out):
    panels = [(SMALL, "arc"), (SMALL, "boolq"), (LARGE, "arc"), (LARGE, "csqa")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
    for ax, (model, ds), tag in zip(axes.flat, panels, "abcd"):
        df = ordered(pd.read_csv(tables / f"e2_{model}_{ds}.csv"))
        x = np.arange(len(df))
        ax.plot(x, df["ece_raw"], "o", color=LIGHT, ms=5, label="raw confidence")
        ax.plot(x, df["ece_Tref"], "s", color=ORANGE, ms=4.5,
                label="temperature from reference format")
        ax.plot(x, df["ece_T"], "D", color=BLUE, ms=4.5, label="temperature fitted per format")
        ax.set_xticks(x, df["quant"])
        ax.set_title(f"{MODEL_NAMES[model]}, {NAMES[ds]}")
        ax.margins(x=0.06)
        letter(ax, tag)
    for ax in axes[:, 0]:
        ax.set_ylabel("Expected calibration error")
    axes[0, 0].set_ylim(0, None)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=3, bbox_to_anchor=(0.06, 1.0),
               handletextpad=0.3, columnspacing=1.4)
    fig.text(0.99, 0.985, "↓ lower = better", ha="right", va="top", fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6, w_pad=1.2)
    fig.savefig(out / "fig_calibration.png")
    return fig


def conformal(tables, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    covs = []
    for ds in ("arc", "csqa", "mmlu"):
        df = ordered(pd.read_csv(tables / f"e2_{LARGE}_{ds}.csv"))
        covs.extend(df["lac_cov"])
        kw = dict(color=DATASET_COLORS[ds], marker="o", ms=4, lw=1.4, label=NAMES[ds])
        axes[0].plot(df["pos"], df["acc"], **kw)
        axes[1].plot(df["pos"], df["lac_size"], **kw)
    used = sorted({q for ds in ("arc", "csqa", "mmlu")
                   for q in pd.read_csv(tables / f"e2_{LARGE}_{ds}.csv")["quant"]},
                  key=QUANTS.index)
    for ax in axes:
        ax.set_xticks([QUANTS.index(q) for q in used], used)
        ax.margins(x=0.05, y=0.08)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy drops sharply only at 2 bits")
    axes[1].set_ylabel("Mean answer-set size (options)")
    axes[1].set_title(f"Answer sets grow; hit rate stays {min(covs):.2f}–{max(covs):.2f}")
    axes[0].legend(loc="lower left")
    letter(axes[0], "a")
    letter(axes[1], "b")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_conformal.png")
    return fig


def cascade(tables, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    tag = f"{SMALL}-Q8_0_{LARGE}-Q4_K_M"
    for ax, ds, lab in zip(axes, ("arc", "csqa", "mmlu"), "abc"):
        cur = pd.read_csv(tables / f"e3_{tag}_{ds}_curve.csv")
        for policy, color, ls, lw, name in (("oracle", LIGHT, ":", 1.4, "perfect hand-off (bound)"),
                                            ("random", GREY, "--", 1.1, "random hand-off"),
                                            ("confidence", BLUE, "-", 1.8,
                                             "cascade, 0.5B confidence")):
            c = cur[cur["policy"] == policy].sort_values("rate")
            ax.plot(c["net_J_per_q"], c["acc"], ls=ls, color=color, lw=lw, label=name)
        big = ordered(pd.read_csv(tables / f"{LARGE}_{ds}_gpu.csv"))
        ax.plot(big["net_j"], big["acc"], "o", color="black", ms=4, zorder=3,
                label="1.5B alone, by format")
        offsets = {"Q8_0": ((-5, 3), "right", "bottom"), "Q3_K_M": ((5, -2), "left", "top"),
                   "Q2_K": ((5, 2), "left", "bottom")}
        for _, r in big.iterrows():
            if r["quant"] in offsets:
                xy, ha, va = offsets[r["quant"]]
                ax.annotate(r["quant"], (r["net_j"], r["acc"]), xytext=xy,
                            textcoords="offset points", fontsize=7, ha=ha, va=va)
        start = cur[(cur["policy"] == "confidence") & (cur["rate"] == 0)].iloc[0]
        ax.plot(start["net_J_per_q"], start["acc"], "o", color=ORANGE, ms=5, zorder=3,
                label="0.5B Q8_0 alone")
        ax.set_title(NAMES[ds])
        ax.set_xlabel("Net energy per question (J)")
        ax.set_xlim(0, None)
        ax.margins(y=0.1)
        letter(ax, lab)
    axes[0].set_ylabel("Accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.2)
    fig.savefig(out / "fig_cascade.png")
    return fig


def efficiency(tables, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    for model in (SMALL, LARGE):
        df = ordered(pd.read_csv(tables / f"{model}_arc_gpu.csv"))
        kw = dict(color=MODEL_COLORS[model], marker="o", ms=4, lw=1.4, label=MODEL_NAMES[model])
        axes[0].plot(df["pos"], df["acc"], **kw)
        axes[1].plot(df["pos"], df["net_j"], **kw)
    for ax in axes:
        ax.set_xticks(range(len(QUANTS)), QUANTS, rotation=35, ha="right")
        ax.margins(x=0.04, y=0.08)
    axes[0].set_ylabel("Accuracy (ARC-Challenge)")
    axes[0].set_title("Fewer bits cost accuracy")
    axes[1].set_ylabel("Net energy per question (J)")
    axes[1].set_ylim(0, None)
    axes[1].set_title("but do not save energy on the Jetson Nano")
    axes[1].legend(loc="center right")
    letter(axes[0], "a")
    letter(axes[1], "b")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_efficiency.png")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    tables, out = Path(args.tables), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    for make in (calibration, conformal, cascade, efficiency):
        fig = make(tables, out)
        plt.close(fig)
        print(f"saved {out / f'fig_{make.__name__}.png'}")


if __name__ == "__main__":
    main()
