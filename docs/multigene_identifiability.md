# Earlier Study: Single-Cell Multi-Gene History Identifiability

This document archives the earlier closed-population multi-gene mRNA kinetics and dense-tissue stress results moved out of the top-level tool `README.md`.

All results below are reproducible via:

```bash
.venv/bin/pytest -v tests/test_exactness.py
.venv/bin/python -u experiments/run_revised_milestones.py
.venv/bin/python experiments/plot_figures.py
```

---

## 1. Theorem 1: Unconstrained Dynamic Genes Add Zero Identifiability
If auxiliary dynamic genes $Y_t$ carry no temporal transition constraint between consecutive frames, gluing any marginal-matching 1-gene trajectory coupling for target gene $X_t$ onto the empirical conditional snapshots $Y_t \mid X_t$ reproduces every $(d + 1)$-dimensional joint snapshot identically at every frame while leaving target reactivation counts unchanged (verified numerically for $d \in \{0, 1, 5, 16, 20, 24\}$: `0 / 40` forced returns despite `100%` true returns).

## 2. Dense-Tissue Stress Test & Revised Milestone 1 (`complete45`, Same-Embryo Disjoint Calibration)
> **Calibration scope note:** Both `other56` (`5,687` steps) and `bg_mmc5` (`877,135` steps) are strictly disjoint tracks **from the same zebrafish embryo** as `complete45` (Eck et al., *Cell Systems* 2026, `PMC13522979`), not an independent embryo.

- **Whole-embryo counts (`mmc5.csv`, frames `8..97`):** `9,676–10,812` nuclei/frame (median `10,136`).
- **3D nearest-neighbor spacing:** Full embryo median `7.101` (mean `7.123`) vs isolated `complete45` median `11.892` (mean `14.885`).
- **Baseline matching:** On isolated `complete45`, unweighted Hungarian min-distance matching achieves `4005 / 4005` (`100.0%`) in 3D and `3993 / 4005` (`99.70%`) in 2D; across all `~10,136` full-embryo nuclei, 1-step 3D nearest-neighbor matching achieves `3979 / 4005` (`99.35%`).
- **Candidate nuclei explosion within $v \cdot \Delta t$:** Mean candidates per cell at `stride = 1` rise from `1.84 / 2.02 / 3.08` (isolated 45) to `11.68` (`c45_s1_max`) / `14.32` (`other56_max`) / `31.31` (`bg_mmc5_max`), and to `192.96 / 231.71 / 461.61` at `stride = 3` (`results/exp1c_full_embryo_density.csv`).
- **Dense-tissue stress test (`45` cells packed at median NN `~6.99`, empirical `other56` speeds, `3` seeds; `results/exp1c_dense_tissue_stress.csv`):**
  - Hard $L_\infty$ (`other56_max`, `avg_deg = 9.74`) drops from `31 / 40` (`77.5%`) to `5.67 / 40` (`14.2%`).
  - Budgeted $L_1$ (`outer = bg_mmc5_max`, `avg_deg = 16.10`) recovers `37.3 / 40` (`93.3%`) only at `kappa = 1.0` (zero mean slack), dropping sharply to `8.0 / 40` (`20.0%`) at `kappa = 1.15` and `4.0 / 40` (`10.0%`) at `kappa = 1.25`.

## 3. Milestone 2: Observation Noise & Correlated Gene Modules (`exp2a_noise_sweep.csv`, `exp2b_correlated_genes.csv`)
In `N = 40, T = 30, gap = 3` (`std(Y_true) = 0.46`, `1-gene` bound = `0%`, `true` = `100%`), the heuristic threshold $d^* = \ln(N) / \ln(1 / \rho)$ holds only under idealized independent noiseless kinetics:
- **Observation noise fragility ($\gamma \Delta t = 0.25, d = 8$, 5 seeds):** Hard-box forced reactivations drop from `100.0%` (`noise=0`) to `95.5%` (`0.025`), `70.0%` (`0.05`), `8.5%` (`0.10`), and `0.0%` (`0.15`). At faster mRNA turnover ($\gamma \Delta t = 0.50$, `noise=0.15`), even $d = 24$ auxiliary genes yield only `1.0%`.
- **Budgeted-$L_1$ kinetic residual (calibrated from an independent $N=400$ cohort via `pop_mean + 4*SE`):** Improves intermediate noise recovery (`noise=0.10, d=8`: `36.0%` vs `8.5%`; `noise=0.15, d=12`: `69.0%` vs `35.0%`), before larger noise overwhelms it.
- **Correlated gene modules ($d = 16, \gamma \Delta t = 0.25$, 5 seeds):** Grouping `16` auxiliary genes into `2` or `4` correlated modules (`corr = 0.99`) collapses forced reactivations from `100.0%` to `0.5%–1.5%` (and `0.0%–0.5%` at `noise = 0.05`).

![Observation noise fragility and correlated module collapse](../results/figures/fig2_noise_and_correlation.png)

## 4. Applicability Limit: Destructive scRNA-seq vs. Live Imaging
Frame-by-frame flow bounds (`solve_graph_min_returns`, `solve_open_population`) require tracking persistent cellular detections across time and therefore apply to live-cell imaging, not destructive time-series scRNA-seq (where different cells are destroyed at each snapshot and only distributional / Waddington-OT couplings exist).
