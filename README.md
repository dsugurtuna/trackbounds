# trackbounds

[![CI](https://github.com/dsugurtuna/trackbounds/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dsugurtuna/trackbounds/actions/workflows/ci.yml)

Software that tracks cells in a microscope film makes one best guess about which cell is which. When cells divide, touch or leave the picture, that guess can be wrong. `trackbounds` works out the lowest and the highest answer that still fit what the film shows. If the two are far apart, your result hangs on the guess. It won't replace a tracker.

**Certified `[min, max]` intervals on single-cell biological event counts across all physically feasible cell trackings.**

Single-cell trackers return one best-guess lineage forest. When cells divide, enter or leave the field of view, skip frames, or crowd together, small linking ambiguities can inflate or erase biological conclusions—such as whether a gene reactivates, switches states, or persists above a threshold.

`trackbounds` replaces single-tracker point estimates with an **exact mathematical audit**: given unlabeled nuclear detections `(t, [z], y, x, signal)` and physical feasibility constraints (maximum nuclear speed, mean-speed budgets, division radius, missed-frame gap length, FOV border zones, and interior birth/death budgets), it solves a state-expanded network flow LP/MILP over HiGHS to certify the exact `[L, U]` interval achievable by **any** physically consistent tracking—and exports verified witness trajectories achieving both bounds.

> **Practical scope note:** Kinematic constraints alone produce **wide intervals** in dense or dividing tissues (for instance `[10, 192]` on CTC HeLa `switch(0->1)`, where ground truth is `40` and `LapTrack` reports `38`, even when total displacement is restricted tightly). Consequently, `trackbounds` is best understood as a modest mathematical auditing and identifiability-warning tool (e.g., detecting when coarse frame rates collapse `L` to `0`), rather than a replacement for appearance- or cost-based cell trackers.

---

## Installation

From a local clone of the repository:

```bash
pip install -e .
# Optional extras (plotting, LapTrack integration, pytest):
pip install -e ".[viz,trackers,dev]"
```

Verify installation (runs closed-population exactness, 28-graph brute-force oracle checks for open populations & mitosis, and adapter/CLI tests; benchmarks requiring the local `data/` directory skip cleanly if not downloaded):

```bash
pytest -v tests
```

## Data Download (Optional, Excluded From Git)

The ~641 MB `data/` directory is excluded from git via `.gitignore`. Small exported example CSVs (`results/examples/`) and precomputed result CSVs (`results/`) are included directly for CLI quickstart and figure plotting.

To re-run the full benchmark scripts from raw datasets:
- **Eck et al. (2026) `her1` live imaging (`PMC13522979`):** download `mmc3.zip`, `mmc4.zip`, `mmc5.csv`, `mmc7.zip` into `data/eck2026/` via `baseline/her1_audit/source.py`.
- **Cell Tracking Challenge `Fluo-N2DL-HeLa` (`training-datasets/Fluo-N2DL-HeLa.zip`):** download and extract into `data/ctc/Fluo-N2DL-HeLa/`, then run `python experiments/extract_ctc_tracks.py`.

---

## Quickstart CLI (`trackbounds audit`)

### 1. Audit a LapTrack run (with `split_df` mitosis table and out-of-sample calibration)

```bash
trackbounds audit results/examples/hela01_sub20_laptrack.csv \
  --format laptrack \
  --split-csv results/examples/hela01_sub20_laptrack_splits.csv \
  --calib-file results/examples/hela02_calib.csv \
  --signal-col signal \
  --query switch --from-val 0 --to-val 1 \
  --division-inheritance inherit \
  --allow-divisions --r-div 36.67 --v-max 41.33 --v-mean 4.80 \
  --border-margin 40 --fov-bounds "0,0:699,1099" \
  --allow-interior-entry --max-interior-entries 10 \
  --allow-interior-exit --max-interior-exits 10 \
  --max-divisions 40 \
  --witness-dir results/examples/cli_witnesses
```

`--witness-dir` writes verified `witness_min.csv` and `witness_max.csv` files (with `track_id`, `parent_track_id`, `signal`, and original spatial coordinates) achieving the exact integer bounds.

### 2. Audit an Ultrack CSV (binarizing continuous fluorescence on the fly)

```bash
trackbounds audit ultrack_tracks.csv \
  --format ultrack \
  --signal-col mean_intensity \
  --threshold 15.0 \
  --query reactivation --gap 3 \
  --v-max 12.0 --max-gap 2 --border-margin 30 \
  --json
```

### 3. Supported Queries (`--query`) and Lineage Semantics

- `reactivation` (`--gap g`): binary `1 0{g,} 1` reactivation.
- `switch` (`--from-val a --to-val b`): ordered transition `a ... b`.
- `reversibility` (`--start-val a --mid-val b --gap g`): `a ... b{g,} ... a`.
- `persistence` (`--length k --target-val a`): `k` consecutive observations of `a`.
- `--division-inheritance {inherit,reset}`: at mitosis (`1 -> 2`), `inherit` passes the mother's automaton state to both daughters (`q_next = tau(q_mother, s_daughter)`), whereas `reset` restarts each daughter from `init(s_daughter)`.

---

## Real-Data Showcase

![trackbounds certified interval showcase](results/figures/fig_trackbounds_showcase.png)

*Reproduce all benchmarks and figure:*
```bash
python -u experiments/run_tool_showcase.py
python experiments/plot_tool_figures.py
```

### 1. Closed Population Across Frame Rates (`Eck et al. 2026`, `complete45`, `gap=3`)
*(45 cells x 90 frames; out-of-sample speeds from `other56` = **same-embryo** disjoint curated tracks: `3D_max = 11.222`, `3D_mean = 1.365`, `2D_max = 6.765`.)*

| Method (`gap=3`) | Stride | True | Hungarian (wrong links) | Certified LP `[L, U]` | Exact MILP | Verdict | Runtime (s) |
|---|---:|---:|---:|---:|---:|---|---:|
| `3D_other56_max` ($L_\infty$) | 1 | 40 | 40 (0) | **[31, 44]** | [31, 44] | `CERTIFIED_POSITIVE_WIDE` | 0.44 |
| `3D_other56_mean` ($L_1$) | 1 | 40 | 40 (0) | **[32, 44]** | — | `CERTIFIED_POSITIVE_WIDE` | 1.79 |
| `2D_other56_max` ($L_\infty$) | 1 | 40 | 40 (12) | **[30, 44]** | — | `CERTIFIED_POSITIVE_WIDE` | 0.36 |
| `3D_other56_max` ($L_\infty$) | 2 | 40 | 40 (0) | **[12, 44]** | — | `CERTIFIED_POSITIVE_WIDE` | 1.35 |
| `2D_other56_max` ($L_\infty$) | 2 | 40 | 41 (12) | **[20, 44]** | — | `CERTIFIED_POSITIVE_WIDE` | 0.93 |
| `3D_other56_max` ($L_\infty$) | 3 | 39 | 39 (0) | **[1, 45]** | — | `CERTIFIED_POSITIVE_WIDE` | 1.98 |
| `3D_other56_mean` ($L_1$) | 3 | 39 | 39 (0) | **[7, 45]** | — | `CERTIFIED_POSITIVE_WIDE` | 6.77 |
| `3D_other56_max` ($L_\infty$) | 4 | 39 | 39 (0) | **[0, 45]** | — | `UNIDENTIFIABLE_ZERO_COMPATIBLE` | 3.88 |
| `3D_other56_mean` ($L_1$) | 4 | 39 | 39 (0) | **[3, 45]** | — | `CERTIFIED_POSITIVE_WIDE` | 6.24 |

Instead of treating interval widening as a negative result, `trackbounds` turns `stride=4` into an explicit **unidentifiability alarm** (`L=0`): at that sampling interval, even 0 true reactivations are physically consistent with the snapshot data.

### 2. Open Population + Missed-Frame Gap-Closing (`Eck et al. 2026`, `all101`, `179` frames)
*(`101` cells, `12,203` detections, `32` entries, `85` exits, `49` internal 1-frame gaps, `true = 89` reactivations; speed limits `1.1 * p99.9` and `1.1 * gap_p99` calibrated from strictly disjoint `bg_mmc5` background nuclei in the same embryo: `3D v_max = 11.902, v_gap = 4.908`, `2D v_max = 7.154, v_gap = 4.910`. **Important:** the entry/exit/gap limits `32 / 85 / 49`—and the `+25%` variant `40 / 106 / 61`—are **oracle budgets taken from the ground-truth curated cohort**, not out-of-sample estimates.)*

| Configuration (`max_gap=2`) | True | `LapTrack` (gap-close) | `LapTrack` (no gap) | Certified LP `[L, U]` | Exact Optimal | Runtime (s) |
|---|---:|---:|---:|---:|---|---:|
| `3D_oracle_exact` (`32, 85, 49` from GT) | 89 | 90 | 93 | **[35, 101]** | `min, max` | 44.90 |
| `3D_oracle_slack25` (`40, 106, 61` from GT) | 89 | 90 | 93 | **[25, 109]** | `min, max` | 54.66 |
| `2D_oracle_exact` (`32, 85, 49` from GT) | 89 | 93 | 97 | **[39, 100]** | `min, max` | 58.52 |
| `2D_oracle_slack25` (`40, 106, 61` from GT) | 89 | 93 | 97 | **[28, 108]** | `min, max` | 68.61 |
| `3D_unconstrained_birth_death` | 89 | 90 | 93 | **[0, 702]** | `min, max` | 22.02 |

Without interior birth/death constraints, a solver can "disappear" every cell before its silent gap and "re-appear" it afterward, collapsing `L = 0` (`[0, 702]`); with oracle cohort-level entry/exit/gap budgets, `L` remains `25–39`.

### 3. Open Population + Real Mitosis (`CTC Fluo-N2DL-HeLa`, Cross-Movie `02 -> 01`)
*(`HeLa-01`: `92` frames, `8,639` detections, `43–137` cells/frame, `94` true divisions. Every threshold and parameter is calibrated independently on `HeLa-02`: `v_max = 41.33 px/frame`, `r_div = 36.67 px`, `v_mean = 3.60 px/frame`, `border_margin = 40 px`, and `2x` scaled interior/division budgets `int_en <= 24`, `int_ex <= 17`, `divs <= 142`. **Signal note:** the binary signal here is **not** endogenous gene activation/repression—it is a threshold on background-subtracted nuclear H2B-GFP fluorescence (`HeLa-02` `q75 = 987.10`), used to test open-population + mitosis solver behavior on real dividing nuclei.)*

| Benchmark (`HeLa-01`, `02->01`) | `dt` (min) | True | `LapTrack` (split) | `LapTrack` (no split) | Certified LP `[L, U]` | Verdict | Runtime (s) |
|---|---:|---:|---:|---:|---:|---|---:|
| `switch(0->1)` (`inherit`, `L1+Linf`) | 5 | 40 | 38 | 69 | **[10, 192]** | `CERTIFIED_POSITIVE_WIDE` | 21.79 |
| `switch(0->1)` (`inherit`, `Linf` only) | 5 | 40 | 38 | 69 | **[10, 253]** | `CERTIFIED_POSITIVE_WIDE` | 8.65 |
| `persistence(len=3)` (`inherit`, `L1+Linf`) | 5 | 37 | 37 | 53 | **[6, 146]** | `CERTIFIED_POSITIVE_WIDE` | 22.88 |
| `reactivation(gap=3)` (`inherit`, `L1+Linf`) | 5 | 43 | 44 | 48 | **[1, 163]** | `CERTIFIED_POSITIVE_WIDE` | 59.52 |
| `reactivation(gap=3)` (`reset`, `L1+Linf`) | 5 | 55 | 52 | 48 | **[0, 138]** | `UNIDENTIFIABLE_ZERO_COMPATIBLE` | 31.62 |
| `reactivation(gap=3)` (`stride=2`, `inherit`) | 10 | 38 | 44 | 37 | **[0, 196]** | `UNIDENTIFIABLE_ZERO_COMPATIBLE` | 62.35 |
| `reactivation(gap=3)` (`stride=3`, `inherit`) | 15 | 27 | 34 | 29 | **[0, 189]** | `UNIDENTIFIABLE_ZERO_COMPATIBLE` | 64.24 |

Additionally, on the dividing `HeLa-01` frames `0..20` window (`switch(0->1)`), exact integer MILP solves both witnesses to optimality in `0.57s` total (`GT = 20`, `MILP = [7, 53]`). Two practical points stand out from this benchmark:
1. **Intervals are wide and do not flag moderate tracker errors:** Turning off division handling in `LapTrack` raises reported `switch(0->1)` transitions from `38` to `69` (vs true `40`), yet `69` still lies well inside `[10, 192]`. Likewise, `LapTrack (split)` drifts to `44` (vs `38`) at `10 min/frame`, where `trackbounds` conservatively outputs an `L = 0` (`[0, 196]`) unidentifiability warning rather than rejecting the tracker directly.
2. **Lineage-rule sensitivity:** At `5 min/frame`, positive `L >= 1` (`[1, 163]`) holds under `"inherit"` mitosis semantics, whereas resetting the automaton state at each division (`"reset"`) permits `0` reactivations (`[0, 138]`).

---

## Formulation Summary & Scope Limits

- **Linear flow conservation with mitosis (`src/trackbounds/solver.py`):**
  For each detection `(t, u)` and compressed automaton state `mq`, flow conservation balances entries `b[t, u]`, moves/gap-closing jumps `m[(t_src, t_dst, u, v), mq]`, exits `x[t, u, mq]`, and division mothers `d[t, u, mq]` feeding daughter edges `s[(t, u, v), mq]`:
  `sum_v s[(t, u, v), mq] = 2 * d[t, u, mq]` and `s[(t, u, v), mq] <= d[t, u, mq]` (ensuring two distinct daughters without quadratic terms).
- **Transition-based objective & `SAFE` compression:** Events are counted on transitions entering `EVENT` (`b`, `m`, and `s`), rather than final-frame survival, so trajectories exiting mid-movie are still counted accurately; unreachable states are merged into `SAFE` for both `min` and `max`.
- **Block-banded budgets:** Global limits on interior/border entries, exits, gaps, divisions, and edge costs are encoded as time-stepped prefix chains `S_t = S_{t-1} + sum_t w * x` to preserve block-tridiagonal sparsity in HiGHS IPM.
- **Independent witness verification:** `verify_open_witness` verifies detection coverage, edge feasibility, exact degree-2 mitosis, all linear budgets, and automaton event counts.
- **Explicit Scope Limits:**
  1. `other56` and `bg_mmc5` in the Eck et al. benchmarks are disjoint tracks from the **same zebrafish embryo** (`HeLa 02 -> 01` is genuinely cross-movie), and the `all101` entry/exit/gap budgets (`32/85/49` and `+25%` slack) are oracle budgets taken from the ground-truth curated cohort.
  2. Allowing arbitrary interior entries/exits makes reactivation trivially compatible with `0` (`[0, 702]` on `all101`), requiring FOV-border zones or calibrated interior budgets.
  3. Kinematic bounds alone remain wide in dense/dividing tissue (for example `[10, 192]` on HeLa `switch(0->1)`, even with tight displacement budgets), and the binary HeLa signal reflects an H2B-GFP nuclear fluorescence threshold rather than gene expression.
  4. Destructive time-series scRNA-seq (where cells are destroyed upon measurement) violates frame-by-frame flow assumptions and is out of scope.

---

## Earlier Synthetic Multi-Gene Study

Earlier results on Theorem 1 (unconstrained auxiliary genes add zero identifiability), dense-tissue candidate explosion (`mmc5.csv`, `~10,136` nuclei/frame), and mRNA kinetic noise/module correlation fragility (`fig2_noise_and_correlation.png`) are documented in [`docs/multigene_identifiability.md`](docs/multigene_identifiability.md).
