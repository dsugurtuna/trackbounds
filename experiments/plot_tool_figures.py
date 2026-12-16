"""Plot certified [min, max] tracking-robustness showcase figure."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    c45_df = pd.read_csv(RESULTS_DIR / "showcase_complete45_intervals.csv")
    all101_df = pd.read_csv(RESULTS_DIR / "showcase_all101_open.csv")
    hela_df = pd.read_csv(RESULTS_DIR / "showcase_ctc_mitosis.csv")

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # Panel A: Eck complete45 closed-population [L, U] vs stride
    sub_3d = c45_df[c45_df["method"] == "3D_other56_max"].sort_values("stride")
    sub_l1 = c45_df[c45_df["method"] == "3D_other56_mean"].sort_values("stride")
    sub_2d = c45_df[c45_df["method"] == "2D_other56_max"].sort_values("stride")

    strides = sub_3d["stride"].to_numpy()
    ax1.fill_between(
        strides,
        sub_3d["lp_lb"],
        sub_3d["lp_ub"],
        color="#3b82f6",
        alpha=0.18,
        label="3D Hard $L_\\infty$ interval $[L, U]$",
    )
    ax1.plot(strides, sub_3d["lp_lb"], "o-", color="#1d4ed8", lw=1.8, ms=5)
    ax1.plot(strides, sub_3d["lp_ub"], "o--", color="#1d4ed8", lw=1.4, ms=4.5)

    ax1.plot(
        strides,
        sub_l1["lp_lb"],
        "s-",
        color="#059669",
        lw=1.7,
        ms=5,
        label="3D Budgeted-$L_1$ lower bound $L$",
    )
    ax1.plot(
        strides,
        sub_2d["tracker_hungarian_events"],
        "o",
        mfc="none",
        mec="#dc2626",
        mew=1.6,
        ms=7,
        label="2D Hungarian tracker (12–14 wrong links)",
    )
    ax1.plot(
        strides,
        sub_3d["true_events"],
        "D",
        color="#111827",
        ms=6,
        zorder=5,
        label="Ground truth reactivations",
    )

    ax1.annotate(
        "[31, 44] (0.44 s)\nstrictly positive",
        xy=(1.02, 31.2),
        xytext=(1.55, 29.0),
        fontsize=8.2,
        color="#1e3a8a",
        arrowprops={"arrowstyle": "->", "color": "#1e3a8a", "lw": 0.9},
    )
    ax1.annotate(
        "[0, 45] warning\n($L=0$ under $L_\\infty$)",
        xy=(3.98, 0.3),
        xytext=(2.65, 13.5),
        fontsize=8.2,
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 0.9},
    )

    ax1.set_xticks(strides)
    ax1.set_xticklabels([f"stride={s}" for s in strides])
    ax1.set_ylim(-2, 50)
    ax1.set_ylabel("Reactivating cells (count)")
    ax1.set_title("A. Temporal Downsampling Turns Bounds Into Warnings\n(Eck complete45, 45 cells, gap=3)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, framealpha=0.95)

    # Panel B: Open-population + mitosis horizontal intervals (Eck all101 + CTC HeLa)
    def _pick_all(cfg: str, label: str) -> dict[str, object]:
        row = all101_df.loc[all101_df["config"] == cfg].iloc[0]
        return {
            "label": label,
            "lb": int(row["lp_lb"]),
            "ub": int(row["lp_ub"]),
            "gt": int(row["true_events"]),
            "lt_main": int(row["laptrack_gapclose_events"]),
            "lt_naive": int(row["laptrack_nogap_events"]),
        }

    def _pick_hela(bm: str, label: str) -> dict[str, object]:
        row = hela_df.loc[hela_df["benchmark"] == bm].iloc[0]
        return {
            "label": label,
            "lb": int(row["lp_lb"]),
            "ub": int(row["lp_ub"]),
            "gt": int(row["true_events"]),
            "lt_main": int(row["laptrack_split_events"]),
            "lt_naive": int(row["laptrack_nosplit_events"]),
        }

    items = [
        _pick_all("3D_exact_budgets", "Eck all101 3D (gap=2, exact budgets)"),
        _pick_all("2D_slack_25pct", "Eck all101 2D (gap=2, +25% slack)"),
        _pick_hela("reactivation(gap=3)_inherit_L1", "HeLa react(3) inherit, 5 min"),
        _pick_hela("reactivation(gap=3)_reset_L1", "HeLa react(3) reset, 5 min"),
        _pick_hela("reactivation(gap=3)_stride2_L1", "HeLa react(3) inherit, 10 min"),
        _pick_hela("switch(0->1)_inherit_L1", "HeLa switch(0→1) inherit, 5 min"),
        _pick_hela("persistence(len=3)_inherit_L1", "HeLa persist(3) inherit, 5 min"),
    ]

    ys = np.arange(len(items))[::-1]
    for idx, (y, it) in enumerate(zip(ys, items)):
        lb, ub = int(it["lb"]), int(it["ub"])
        is_zero = lb == 0
        bar_col = "#f59e0b" if is_zero else "#2563eb"
        edge_col = "#b45309" if is_zero else "#1e40af"
        ax2.barh(
            y,
            max(1, ub - lb),
            left=lb,
            height=0.48,
            color=bar_col,
            alpha=0.25 if is_zero else 0.28,
            edgecolor=edge_col,
            linewidth=1.3,
            linestyle="--" if is_zero else "-",
            label="Certified [L, U] (L=0 warning)" if (is_zero and idx == 3) else (
                "Certified [L, U] (L>0)" if (not is_zero and idx == 0) else None
            ),
        )
        ax2.plot([lb, lb], [y - 0.24, y + 0.24], color=edge_col, lw=2.2)
        ax2.plot([ub, ub], [y - 0.24, y + 0.24], color=edge_col, lw=1.6)
        ax2.text(
            ub + 3.5,
            y,
            f"[{lb}, {ub}]",
            va="center",
            ha="left",
            fontsize=8.2,
            color=edge_col,
            fontweight="bold" if is_zero else "normal",
        )

    gts = [it["gt"] for it in items]
    lt_mains = [it["lt_main"] for it in items]
    lt_naives = [it["lt_naive"] for it in items]
    ax2.scatter(gts, ys + 0.10, marker="o", s=42, color="#111827", zorder=6, label="Ground truth")
    ax2.scatter(
        lt_mains,
        ys,
        marker="^",
        s=46,
        color="#059669",
        zorder=6,
        label="LapTrack (gap-close / split)",
    )
    ax2.scatter(
        lt_naives,
        ys - 0.12,
        marker="X",
        s=52,
        color="#dc2626",
        zorder=6,
        label="LapTrack (no gap-close / no split)",
    )

    ax2.set_yticks(ys)
    ax2.set_yticklabels([str(it["label"]) for it in items])
    ax2.set_xlim(-6, 265)
    ax2.set_xlabel("Biological event count")
    ax2.set_title(
        "B. Open Populations & Mitosis: Tracker Errors vs Certified Intervals\n"
        "(Eck all101 disjoint-bg & CTC HeLa cross-movie 02→01; unconstrained all101 = [0, 702])"
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, framealpha=0.95, ncol=1)

    fig.tight_layout(w_pad=2.5)
    out_png = FIG_DIR / "fig_trackbounds_showcase.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
