"""Generate honest, publication-grade figures for revised Milestone 1 and Milestone 2."""

from __future__ import annotations

from pathlib import Path

from matplotlib.ticker import NullFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def plot_fig1(
    df1a: pd.DataFrame,
    df1b: pd.DataFrame,
    df1c_stress: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot Exp 1A (independent bounds + dense stress) and Exp 1B (fixed-speed stride collapse)."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=300)

    # --- Panel A: Independent speed bounds on complete45 (gap=3) + dense tissue stress ---
    x_inf = 5.0
    sub1a = df1a[df1a["gap"] == 3].copy()

    hard_styles = [
        ("3D_ZYX", "3D Z-Y-X hard L_inf (other56_max)", "#1f77b4", "o", "-"),
        ("2D_YX", "2D Y-X hard L_inf (other56_max)", "#ff7f0e", "s", "-"),
        ("1D_AP_linear", "1D A-P linear hard L_inf (other56_max)", "#2ca02c", "^", "-"),
    ]
    for dname, label, color, marker, ls in hard_styles:
        g = sub1a[
            (sub1a["dim"] == dname)
            & (sub1a["constraint_type"] == "hard_Linf")
            & (sub1a["cal_source"] == "other56_max")
        ].sort_values("kappa")
        xs = np.where(np.isinf(g["kappa"]), x_inf, g["kappa"])
        ax1.plot(
            xs,
            100.0 * g["recovery_int_lb"],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=5.2,
            label=label,
        )

    # Budgeted L1 on 3D_ZYX and 1D_AP_linear (other56_mean)
    for dname, label, color, marker in [
        ("3D_ZYX", "3D Z-Y-X budgeted L_1 (other56_mean)", "#0b4f8a", "D"),
        ("1D_AP_linear", "1D A-P linear budgeted L_1 (other56_mean)", "#136f2a", "v"),
    ]:
        g_b = sub1a[
            (sub1a["dim"] == dname)
            & (sub1a["constraint_type"] == "budgeted_L1")
            & (sub1a["cal_source"] == "other56_mean")
        ].sort_values("kappa")
        xs_b = np.where(np.isinf(g_b["kappa"]), x_inf, g_b["kappa"])
        ax1.plot(
            xs_b,
            100.0 * g_b["recovery_int_lb"],
            color=color,
            marker=marker,
            linestyle="--",
            linewidth=1.8,
            markersize=5.0,
            label=label,
        )

    # Dense-tissue stress test markers (mean over 3 seeds at real NN=7.1 spacing)
    dense_h = df1c_stress[df1c_stress["constraint_type"] == "hard_Linf"]
    ax1.scatter(
        [1.0],
        [100.0 * dense_h["recovery_int_lb"].mean()],
        color="#d62728",
        marker="X",
        s=85,
        zorder=6,
        label=f"Dense tissue 3D hard L_inf ({100*dense_h['recovery_int_lb'].mean():.1f}%)",
    )
    dense_b = df1c_stress[df1c_stress["constraint_type"] == "budgeted_L1"].groupby("kappa", as_index=False)["recovery_int_lb"].mean()
    ax1.plot(
        dense_b["kappa"],
        100.0 * dense_b["recovery_int_lb"],
        color="#d62728",
        marker="*",
        linestyle=":",
        linewidth=1.8,
        markersize=7.5,
        zorder=6,
        label="Dense tissue 3D budgeted L_1",
    )

    ax1.axhline(7.5, color="#555555", linestyle="--", linewidth=1.1, label="1-gene baseline (3/40 = 7.5%)")
    ax1.set_xscale("log")
    ticks = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0, x_inf]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(["1.0", "1.1", "1.25", "1.5", "2.0", "3.0", r"$\infty$"])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlim(0.95, 5.6)
    ax1.set_ylim(-2, 100)
    ax1.set_xlabel(r"Independent calibration multiplier $\kappa$")
    ax1.set_ylabel("Forced reactivations (% of 40 true)")
    ax1.set_title("A. Out-of-sample bounds (45-cell sparse vs dense tissue)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93)

    # --- Panel B: Fixed-speed temporal subsampling (gap=3) ---
    sub1b = df1b[df1b["gap"] == 3].copy()
    curves_b = [
        ("3D_other56_mean", "3D budgeted L_1 (fixed mean=1.365)", "#0b4f8a", "--", "D"),
        ("3D_c45_s1_max", "3D hard L_inf (fixed 10.44)", "#1f77b4", "-", "o"),
        ("3D_other56_max", "3D hard L_inf (fixed other56=11.22)", "#17becf", "-", "^"),
        ("2D_other56_max", "2D hard L_inf (fixed other56=6.77)", "#ff7f0e", "-", "s"),
        ("baseline_1gene", "1-gene baseline (unconstrained)", "#555555", ":", "x"),
    ]
    for lbl, legend_txt, color, ls, marker in curves_b:
        g = sub1b[sub1b["label"] == lbl].sort_values("stride")
        ax2.plot(
            g["stride"],
            100.0 * g["recovery_int_lb"],
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.0,
            markersize=5.4,
            label=legend_txt,
        )

    ax2.set_xticks([1, 2, 3, 4, 5, 6])
    ax2.set_ylim(-3, 100)
    ax2.set_xlabel(r"Temporal subsampling stride $\Delta t$ (frames, speed held fixed)")
    ax2.set_ylabel("Forced reactivations (% of true)")
    ax2.set_title("B. Collapse under fixed-speed temporal subsampling (gap=3)")
    ax2.grid(True, linestyle=":", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2(df2a: pd.DataFrame, df2b: pd.DataFrame, out_path: Path) -> None:
    """Plot Exp 2A (observation noise + L_inf vs L_1) and Exp 2B (correlated gene modules)."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=300)

    # --- Panel A: Noise sensitivity (gamma_dt = 0.25, N = 40) ---
    sub_a = df2a[np.isclose(df2a["gamma_dt"], 0.25)].copy()
    noise_styles = [
        (0.0, "#1f77b4", "o"),
        (0.025, "#17becf", "^"),
        (0.05, "#ff7f0e", "s"),
        (0.10, "#d62728", "D"),
        (0.15, "#7f7f7f", "v"),
    ]
    for ns, color, marker in noise_styles:
        g = (
            sub_a[(np.isclose(sub_a["obs_noise"], ns)) & (sub_a["constraint_type"] == "hard_box")]
            .groupby("d", as_index=False)
            .agg(mean=("recovery_int_lb", "mean"), vmin=("recovery_int_lb", "min"), vmax=("recovery_int_lb", "max"))
            .sort_values("d")
        )
        ax1.plot(
            g["d"],
            100.0 * g["mean"],
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=1.9,
            markersize=4.8,
            label=f"Hard box, noise={ns:.3g}",
        )
        ax1.fill_between(g["d"], 100.0 * g["vmin"], 100.0 * g["vmax"], color=color, alpha=0.10)

    for ns, color in [(0.05, "#ff7f0e"), (0.10, "#d62728"), (0.15, "#4d4d4d")]:
        gb = (
            sub_a[(np.isclose(sub_a["obs_noise"], ns)) & (sub_a["constraint_type"] == "budgeted_L1")]
            .groupby("d", as_index=False)
            .agg(mean=("recovery_int_lb", "mean"))
            .sort_values("d")
        )
        ax1.plot(
            gb["d"],
            100.0 * gb["mean"],
            color=color,
            marker="*",
            linestyle="--",
            linewidth=1.7,
            markersize=6.8,
            label=f"Budgeted L_1, noise={ns:.3g}",
        )

    ax1.set_xlim(-0.5, 24.5)
    ax1.set_ylim(-3, 103)
    ax1.set_xlabel("Number of dynamic mRNA genes $d$")
    ax1.set_ylabel("Forced reactivations (% of true)")
    ax1.set_title(r"A. Fragility to observation noise ($\gamma\Delta t=0.25$, $N=40$)")
    ax1.grid(True, linestyle=":", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1)

    # --- Panel B: Correlated gene modules (d = 16, N = 40, gamma_dt = 0.25) ---
    mod_styles = [
        (16, 0.0, "#1f77b4", "o", "-"),
        (8, 0.0, "#2ca02c", "s", "-"),
        (4, 0.0, "#ff7f0e", "^", "-"),
        (2, 0.0, "#d62728", "D", "-"),
        (8, 0.05, "#2ca02c", "s", "--"),
        (4, 0.05, "#ff7f0e", "^", "--"),
    ]
    for nmod, ns, color, marker, ls in mod_styles:
        g = (
            df2b[(df2b["n_modules"] == nmod) & (np.isclose(df2b["obs_noise"], ns))]
            .groupby("corr_strength", as_index=False)
            .agg(mean=("recovery_int_lb", "mean"), vmin=("recovery_int_lb", "min"), vmax=("recovery_int_lb", "max"))
            .sort_values("corr_strength")
        )
        ax2.plot(
            g["corr_strength"],
            100.0 * g["mean"],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=5.2,
            label=f"{nmod} modules, noise={ns:.2g}",
        )
        if ns == 0.0:
            ax2.fill_between(g["corr_strength"], 100.0 * g["vmin"], 100.0 * g["vmax"], color=color, alpha=0.10)

    ax2.set_xticks([0.0, 0.7, 0.9, 0.99])
    ax2.set_ylim(-3, 103)
    ax2.set_xlabel("Module correlation strength")
    ax2.set_ylabel("Forced reactivations (% of true)")
    ax2.set_title(r"B. Effective-dimension collapse under module correlation ($d=16$)")
    ax2.grid(True, linestyle=":", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res_dir = ROOT / "results"
    fig_dir = res_dir / "figures"

    df1a = pd.read_csv(res_dir / "exp1a_independent_bounds.csv")
    df1b = pd.read_csv(res_dir / "exp1b_fixed_speed_stride.csv")
    df1c_stress = pd.read_csv(res_dir / "exp1c_dense_tissue_stress.csv")
    df2a = pd.read_csv(res_dir / "exp2a_noise_sweep.csv")
    df2b = pd.read_csv(res_dir / "exp2b_correlated_genes.csv")

    plot_fig1(df1a, df1b, df1c_stress, fig_dir / "fig1_her1_identifiability.png")
    plot_fig2(df2a, df2b, fig_dir / "fig2_noise_and_correlation.png")
    print("Generated revised figures successfully.")


if __name__ == "__main__":
    main()
