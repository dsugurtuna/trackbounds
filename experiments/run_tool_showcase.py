"""Run all real-data trackbounds benchmarks across Eck et al. (2026) and CTC HeLa."""

from __future__ import annotations

from pathlib import Path
import sys

from laptrack import LapTrack
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "baseline" / "her1_audit"))

import source as eck_source  # noqa: E402
from automaton_graph import (  # noqa: E402
    count_returns_matrix,
    solve_graph_bounds,
    verify_witness,
)
from biophysics import (  # noqa: E402
    anonymize_observations,
    build_velocity_graph_with_costs,
    load_eck_complete45,
    load_eck_independent_calibration,
)
from trackbounds.audit import _classify_verdict, audit_tracks  # noqa: E402
from trackbounds.automata import (  # noqa: E402
    count_lineage_events,
    persistence_automaton,
    reactivation_automaton,
    switch_automaton,
)
from trackbounds.graph import calibrate_from_tracks  # noqa: E402
from trackbounds.io import laptrack_to_dataframe  # noqa: E402

RESULTS_DIR = ROOT / "results"
EXAMPLES_DIR = RESULTS_DIR / "examples"


def _run_hungarian_tracker(
    coords: np.ndarray, signals: np.ndarray, gap: int = 3
) -> tuple[int, int]:
    """Run unweighted linear-sum-assignment tracker and return (events, wrong_links)."""
    T, N, _ = coords.shape
    paths = np.zeros((N, T), dtype=np.int64)
    paths[:, 0] = np.arange(N, dtype=np.int64)
    wrong = 0
    for t in range(T - 1):
        dmat = np.linalg.norm(coords[t, :, None, :] - coords[t + 1, None, :, :], axis=2)
        r_idx, c_idx = linear_sum_assignment(dmat)
        wrong += int(np.sum(r_idx != c_idx))
        nm = np.empty(N, dtype=np.int64)
        nm[r_idx] = c_idx
        paths[:, t + 1] = nm[paths[:, t]]
    t_grid = np.arange(T)[None, :]
    tracked_sig = signals[t_grid, paths]
    return count_returns_matrix(tracked_sig, gap=gap), wrong


def run_complete45_intervals(data_dir: Path) -> pd.DataFrame:
    """Benchmark 1: Closed-population certified [min, max] intervals across strides."""
    print("=== Benchmark 1: Eck complete45 closed-population [min, max] ===")
    c45 = load_eck_complete45(data_dir)
    cal = load_eck_independent_calibration(data_dir)
    rows: list[dict[str, object]] = []

    methods = [
        ("3D_other56_max", "pos3d", cal["other56"]["3D_ZYX"]["max"], None, cal["other56"]["3D_ZYX"]["max"]),
        (
            "3D_other56_mean",
            "pos3d",
            cal["bg_mmc5"]["3D_ZYX"]["max"],
            cal["other56"]["3D_ZYX"]["mean"],
            cal["other56"]["3D_ZYX"]["mean"],
        ),
        ("2D_other56_max", "pos2d", cal["other56"]["2D_YX"]["max"], None, cal["other56"]["2D_YX"]["max"]),
    ]

    for stride in (1, 2, 3, 4):
        sig_s = c45["signals"][::stride]
        scans_s = c45["scans"][::stride]
        T_s, N = sig_s.shape
        true_ret = count_returns_matrix(sig_s.T, gap=3)

        for label, coord_key, v_outer, v_mean, limit_val in methods:
            coords_s = c45[coord_key][::stride]
            hung_ret, wrong_links = _run_hungarian_tracker(coords_s, sig_s, gap=3)

            shuf_sig, [shuf_coords], _ = anonymize_observations(
                sig_s, [coords_s], seed=100 + stride
            )
            edges, speeds = build_velocity_graph_with_costs(shuf_coords, scans_s, v_outer)
            budget = None if v_mean is None else float(v_mean) * float((T_s - 1) * N)

            lp_bounds = solve_graph_bounds(
                shuf_sig,
                edges,
                gap=3,
                integer=False,
                edge_costs=speeds if budget is not None else None,
                cost_budget=budget,
                time_limit=30.0,
            )
            lb = lp_bounds["lower_bound"]
            ub = lp_bounds["upper_bound"]
            assert lb is not None and ub is not None
            assert lb <= true_ret <= ub, (
                f"Truth {true_ret} outside [{lb}, {ub}] for {label} stride={stride}"
            )

            milp_lb = None
            milp_ub = None
            if label == "3D_other56_max" and stride == 1:
                m_bounds = solve_graph_bounds(
                    shuf_sig,
                    edges,
                    gap=3,
                    integer=True,
                    construct=True,
                    time_limit=15.0,
                )
                if m_bounds["min_res"]["success"]:
                    milp_lb = m_bounds["lower_bound"]
                    verify_witness(
                        shuf_sig,
                        edges,
                        m_bounds["min_res"]["paths_idx"],
                        gap=3,
                        expected_returns=int(round(m_bounds["min_res"]["obj"])),
                    )
                if m_bounds["max_res"]["success"]:
                    milp_ub = m_bounds["upper_bound"]
                    verify_witness(
                        shuf_sig,
                        edges,
                        m_bounds["max_res"]["paths_idx"],
                        gap=3,
                        expected_returns=int(round(m_bounds["max_res"]["obj"])),
                    )

            verdict = _classify_verdict(hung_ret, lb, ub)
            rt = float(
                lp_bounds["min_res"]["runtime_sec"] + lp_bounds["max_res"]["runtime_sec"]
            )
            rows.append(
                {
                    "method": label,
                    "calibration_scope": "same_embryo_disjoint_tracks",
                    "limit_value": float(limit_val),
                    "stride": int(stride),
                    "T_frames": int(T_s),
                    "N_cells": int(N),
                    "true_events": int(true_ret),
                    "tracker_hungarian_events": int(hung_ret),
                    "tracker_wrong_links": int(wrong_links),
                    "lp_lb": int(lb),
                    "lp_ub": int(ub),
                    "milp_lb": milp_lb,
                    "milp_ub": milp_ub,
                    "verdict": verdict,
                    "lp_runtime_sec": round(rt, 3),
                }
            )
            print(
                f"  {label:16s} stride={stride}: true={true_ret}, hung={hung_ret} "
                f"(err_links={wrong_links}), LP=[{lb}, {ub}], MILP=[{milp_lb}, {milp_ub}] "
                f"-> {verdict} ({rt:.2f}s)"
            )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS_DIR / "showcase_complete45_intervals.csv", index=False)
    return df_out


def _calibrate_bg_mmc5(data_dir: Path) -> dict[str, dict[str, float]]:
    """Compute strictly disjoint speed calibration from background mmc5 tracks across all scans."""
    eck_source.build(data_dir)
    scale = np.array([1.0, 0.485, 0.485], dtype=np.float64)
    all101_ids = set(eck_source.ids.astype(int).tolist())
    mmc5 = pd.read_csv(data_dir / "mmc5.csv")
    bg = mmc5[~mmc5["track_id"].isin(all101_ids)].sort_values(["track_id", "t"])
    bt = bg["t"].to_numpy(dtype=np.int64)
    bi = bg["track_id"].to_numpy(dtype=np.int64)
    bpts = bg[["z", "y", "x"]].to_numpy(dtype=np.float64) * scale[None, :]
    same = bi[1:] == bi[:-1]
    df_st = bt[1:] - bt[:-1]
    bdt = (eck_source.scans[bt[1:]] - eck_source.scans[bt[:-1]]).astype(np.float64)
    m1 = same & (df_st == 1)
    m2 = same & (df_st == 2)

    out: dict[str, dict[str, float]] = {}
    for dname, sl in [("3D", slice(None)), ("2D", slice(1, None))]:
        diff1 = bpts[1:][m1, sl] - bpts[:-1][m1, sl]
        sp1 = np.linalg.norm(diff1, axis=1) / bdt[m1]
        diff2 = bpts[1:][m2, sl] - bpts[:-1][m2, sl]
        sp2 = np.linalg.norm(diff2, axis=1) / bdt[m2]
        out[dname] = {
            "mean": float(sp1.mean()),
            "p99_9": float(np.quantile(sp1, 0.999)),
            "max": float(sp1.max()),
            "gap_p99": float(np.quantile(sp2, 0.99)),
            "gap_max": float(sp2.max()),
        }
    return out


def run_all101_open_showcase(data_dir: Path) -> pd.DataFrame:
    """Benchmark 2: Real open-population + missing-frame gap-closing on Eck all101."""
    print("\n=== Benchmark 2: Eck all101 open-population + gap-closing ===")
    eck_source.build(data_dir)
    bg_cal = _calibrate_bg_mmc5(data_dir)
    print(f"  Disjoint bg_mmc5 calibration: 3D={bg_cal['3D']}, 2D={bg_cal['2D']}")

    scale = np.array([1.0, 0.485, 0.485], dtype=np.float64)
    df_all = eck_source.tracks.sort_values(["track_id", "t"]).copy()
    df_all[["z", "y", "x"]] = df_all[["z", "y", "x"]].to_numpy(dtype=np.float64) * scale[None, :]
    df_all["signal"] = [
        int(eck_source.Y[np.searchsorted(eck_source.ids, tid), int(t)])
        for tid, t in zip(df_all["track_id"], df_all["t"])
    ]
    df_all["time"] = eck_source.scans[df_all["t"].to_numpy(dtype=np.int64)].astype(float)
    df_all["parent_track_id"] = -1

    aut3 = reactivation_automaton(gap=3)
    gt_stats = count_lineage_events(df_all, aut3)
    true_ev = gt_stats["events"]
    assert true_ev == 89 and gt_stats["n_gaps"] == 49
    assert gt_stats["n_entries"] == 32 and gt_stats["n_exits"] == 85

    # Run LapTrack on anonymized all101 detections (3D & 2D, with and without gap closing).
    dt_med = float(np.median(np.diff(eck_source.scans)))
    lt_summary: dict[str, dict[str, int]] = {}
    for dname, cols, v_ref in [
        ("3D", ["z", "y", "x"], 1.1 * bg_cal["3D"]["p99_9"]),
        ("2D", ["y", "x"], 1.1 * bg_cal["2D"]["p99_9"]),
    ]:
        lt_in = df_all[["t", "signal"] + cols].rename(columns={"t": "frame"}).reset_index(drop=True)
        for gap_close, gcut in [(False, False), (True, (2.0 * dt_med * 1.1 * bg_cal[dname]["gap_p99"]) ** 2)]:
            lt = LapTrack(
                cutoff=(v_ref * dt_med) ** 2,
                gap_closing_cutoff=gcut,
                gap_closing_max_frame_count=2 if gap_close else 1,
                splitting_cutoff=False,
            )
            tdf, sdf, _ = lt.predict_dataframe(
                lt_in, coordinate_cols=cols, only_coordinate_cols=False
            )
            comb = laptrack_to_dataframe(tdf, sdf).rename(columns={"frame": "t"})
            rep = count_lineage_events(comb, aut3)
            key = f"{dname}_gap{int(gap_close)}"
            lt_summary[key] = rep
            print(
                f"  LapTrack {key:10s}: events={rep['events']} (GT=89), "
                f"tracks={rep['n_tracks']} (GT=101), gaps={rep['n_gaps']}, "
                f"entries={rep['n_entries']}, exits={rep['n_exits']}"
            )

    rows: list[dict[str, object]] = []
    configs = [
        (
            "3D_exact_budgets",
            ["z", "y", "x"],
            1.1 * bg_cal["3D"]["p99_9"],
            1.1 * bg_cal["3D"]["gap_p99"],
            32,
            85,
            49,
            lt_summary["3D_gap1"]["events"],
            lt_summary["3D_gap0"]["events"],
        ),
        (
            "3D_slack_25pct",
            ["z", "y", "x"],
            1.1 * bg_cal["3D"]["p99_9"],
            1.1 * bg_cal["3D"]["gap_p99"],
            40,
            106,
            61,
            lt_summary["3D_gap1"]["events"],
            lt_summary["3D_gap0"]["events"],
        ),
        (
            "2D_exact_budgets",
            ["y", "x"],
            1.1 * bg_cal["2D"]["p99_9"],
            max(4.91, 1.1 * bg_cal["2D"]["gap_p99"]),
            32,
            85,
            49,
            lt_summary["2D_gap1"]["events"],
            lt_summary["2D_gap0"]["events"],
        ),
        (
            "2D_slack_25pct",
            ["y", "x"],
            1.1 * bg_cal["2D"]["p99_9"],
            max(4.91, 1.1 * bg_cal["2D"]["gap_p99"]),
            40,
            106,
            61,
            lt_summary["2D_gap1"]["events"],
            lt_summary["2D_gap0"]["events"],
        ),
        (
            "3D_unconstrained_birth_death",
            ["z", "y", "x"],
            1.1 * bg_cal["3D"]["p99_9"],
            1.1 * bg_cal["3D"]["gap_p99"],
            None,
            None,
            49,
            lt_summary["3D_gap1"]["events"],
            lt_summary["3D_gap0"]["events"],
        ),
    ]

    for label, cols, vmax, vgap, b_en, b_ex, b_gap, lt_gc, lt_nogc in configs:
        res = audit_tracks(
            df_all,
            coord_cols=cols,
            automaton=aut3,
            time_col="time",
            v_max=vmax,
            v_gap_max=vgap,
            max_gap=2,
            allow_interior_entry=True,
            allow_interior_exit=True,
            max_total_entries=b_en,
            max_total_exits=b_ex,
            max_gaps=b_gap,
            allow_divisions=False,
            integer=False,
            time_limit=45.0,
        )
        lb, ub = res.lower_bound, res.upper_bound
        assert lb is not None and ub is not None
        assert lb <= true_ev <= ub, f"all101 truth {true_ev} outside [{lb}, {ub}] for {label}"
        rt = res.min_runtime_sec + res.max_runtime_sec
        verdict = _classify_verdict(lt_gc, lb, ub)
        rows.append(
            {
                "config": label,
                "calibration_scope": "same_embryo_background_disjoint",
                "v_max": round(vmax, 3),
                "v_gap_max": round(vgap, 3),
                "max_entries": b_en,
                "max_exits": b_ex,
                "max_gaps": b_gap,
                "true_events": true_ev,
                "laptrack_gapclose_events": lt_gc,
                "laptrack_nogap_events": lt_nogc,
                "lp_lb": lb,
                "lp_ub": ub,
                "min_optimal": bool(res.min_res["optimal"]),
                "max_optimal": bool(res.max_res["optimal"]),
                "verdict": verdict,
                "lp_runtime_sec": round(rt, 2),
            }
        )
        print(
            f"  {label:28s}: GT={true_ev}, LapTrack(gc/nogc)={lt_gc}/{lt_nogc}, "
            f"LP=[{lb}, {ub}], opt=({res.min_res['optimal']},{res.max_res['optimal']}) ({rt:.2f}s)"
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS_DIR / "showcase_all101_open.csv", index=False)
    return df_out


def run_ctc_hela_showcase() -> pd.DataFrame:
    """Benchmark 3: Real open-population + mitosis on CTC HeLa (Movie 02 -> Movie 01)."""
    print("\n=== Benchmark 3: CTC Fluo-N2DL-HeLa cross-movie (02 -> 01) mitosis showcase ===")
    ctc = ROOT / "data" / "ctc"
    h1 = pd.read_csv(ctc / "hela_01.csv")
    h2 = pd.read_csv(ctc / "hela_02.csv")
    fov_hela = (np.array([0.0, 0.0]), np.array([699.0, 1099.0]))
    border_margin = 40.0

    # Derive 100% of parameters strictly from Movie 02 (hela_02.csv).
    cal2 = calibrate_from_tracks(h2, ["y", "x"], fov_bounds=fov_hela, border_margin=border_margin)
    h2_s = h2.sort_values(["track_id", "t"])
    same = h2_s["track_id"].to_numpy()[1:] == h2_s["track_id"].to_numpy()[:-1]
    dt = h2_s["t"].to_numpy()[1:] - h2_s["t"].to_numpy()[:-1]
    sp2 = np.linalg.norm(
        h2_s[["y", "x"]].to_numpy()[1:] - h2_s[["y", "x"]].to_numpy()[:-1], axis=1
    )[same & (dt == 1)]

    q75_h2 = float(h2["mean_intensity_bgsub"].quantile(0.75))
    v_max = 1.5 * float(np.quantile(sp2, 0.999))  # 41.33 px/frame
    r_div = float(cal2["div_dist"]["max"])  # 36.67 px
    v_mean_b = 1.5 * float(cal2["step_speed"]["mean"])  # 3.60 px/frame
    scale_det = len(h1) / len(h2)
    max_int_en = int(np.ceil(2.0 * cal2["interior_entries"] * scale_det))  # 24
    max_int_ex = int(np.ceil(2.0 * cal2["interior_exits"] * scale_det))  # 17
    max_divs = int(np.ceil(2.0 * cal2["n_divisions"] * scale_det))  # 142
    print(
        f"  Calibrated from HeLa-02: q75={q75_h2:.2f}, v_max={v_max:.2f}, r_div={r_div:.2f}, "
        f"v_mean={v_mean_b:.2f}, int_en<={max_int_en}, int_ex<={max_int_ex}, divs<={max_divs}"
    )

    h1_bin = h1.copy()
    h1_bin["signal"] = (h1_bin["mean_intensity_bgsub"] >= q75_h2).astype(int)

    specs = [
        ("reactivation(gap=3)_inherit_L1", 1, reactivation_automaton(3), "inherit", v_mean_b),
        ("reactivation(gap=3)_inherit_Linf", 1, reactivation_automaton(3), "inherit", None),
        ("reactivation(gap=3)_reset_L1", 1, reactivation_automaton(3), "reset", v_mean_b),
        ("switch(0->1)_inherit_L1", 1, switch_automaton(0, 1), "inherit", v_mean_b),
        ("switch(0->1)_inherit_Linf", 1, switch_automaton(0, 1), "inherit", None),
        ("persistence(len=3)_inherit_L1", 1, persistence_automaton(3, 1), "inherit", v_mean_b),
        ("reactivation(gap=3)_stride2_L1", 2, reactivation_automaton(3), "inherit", v_mean_b),
        ("reactivation(gap=3)_stride3_L1", 3, reactivation_automaton(3), "inherit", v_mean_b),
    ]

    # Cache LapTrack predictions per stride so they are identical across queries.
    lt_cache: dict[tuple[int, bool], pd.DataFrame] = {}
    for stride in (1, 2, 3):
        sub = h1_bin[h1_bin["t"] % stride == 0].copy().reset_index(drop=True)
        fmap = {int(f): i for i, f in enumerate(np.sort(sub["t"].unique()))}
        lt_in = sub[["t", "y", "x", "signal"]].copy()
        lt_in["frame"] = lt_in["t"].map(fmap)
        for split_on in (True, False):
            lt = LapTrack(
                cutoff=(v_max * stride) ** 2,
                splitting_cutoff=(r_div * stride) ** 2 if split_on else False,
                gap_closing_cutoff=False,
            )
            tdf, sdf, _ = lt.predict_dataframe(
                lt_in.drop(columns=["t"]), coordinate_cols=["y", "x"], only_coordinate_cols=False
            )
            comb = laptrack_to_dataframe(tdf, sdf).rename(columns={"frame": "t"})
            lt_cache[(stride, split_on)] = comb

    rows: list[dict[str, object]] = []
    for label, stride, aut, inh, vm in specs:
        sub = h1_bin[h1_bin["t"] % stride == 0].copy().reset_index(drop=True)
        gt_res = count_lineage_events(sub, aut, inh)
        gt_ev = gt_res["events"]

        lt_split_res = count_lineage_events(lt_cache[(stride, True)], aut, inh)
        lt_nosplit_res = count_lineage_events(lt_cache[(stride, False)], aut, inh)

        r_audit = audit_tracks(
            sub,
            coord_cols=["y", "x"],
            automaton=aut,
            division_inheritance=inh,
            v_max=v_max,
            v_div_max=r_div,
            v_mean=vm,
            border_margin=border_margin,
            fov_bounds=fov_hela,
            allow_border_entry=True,
            allow_border_exit=True,
            allow_interior_entry=True,
            allow_interior_exit=True,
            allow_divisions=True,
            max_interior_entries=max_int_en,
            max_interior_exits=max_int_ex,
            max_divisions=max_divs,
            integer=False,
            time_limit=45.0,
        )
        lb, ub = r_audit.lower_bound, r_audit.upper_bound
        assert lb is not None and ub is not None
        assert lb <= gt_ev <= ub, f"HeLa truth {gt_ev} outside [{lb}, {ub}] for {label}"
        rt = r_audit.min_runtime_sec + r_audit.max_runtime_sec
        verdict_split = _classify_verdict(lt_split_res["events"], lb, ub)
        rows.append(
            {
                "benchmark": label,
                "calibration_scope": "cross_movie_independent_hela02",
                "stride": stride,
                "dt_minutes": 5 * stride,
                "query": aut.name,
                "division_inheritance": inh,
                "budget_type": "L1+Linf" if vm is not None else "Linf_only",
                "n_frames": int(sub["t"].nunique()),
                "n_detections": int(len(sub)),
                "true_events": int(gt_ev),
                "true_divisions": int(gt_res["n_divisions"]),
                "laptrack_split_events": int(lt_split_res["events"]),
                "laptrack_split_divisions": int(lt_split_res["n_divisions"]),
                "laptrack_nosplit_events": int(lt_nosplit_res["events"]),
                "lp_lb": int(lb),
                "lp_ub": int(ub),
                "verdict": verdict_split,
                "lp_runtime_sec": round(rt, 2),
            }
        )
        print(
            f"  {label:32s}: GT={gt_ev:3d}, LT(split)={lt_split_res['events']:3d}, "
            f"LT(nosplit)={lt_nosplit_res['events']:3d}, LP=[{lb:3d}, {ub:3d}] "
            f"-> {verdict_split} ({rt:.2f}s)"
        )

    # Also solve an exact integer MILP + verified witnesses on HeLa-01 frames 0..20 and export LapTrack CSVs for CLI demo.
    sub20 = h1_bin[h1_bin["t"] <= 20].copy().reset_index(drop=True)
    lt20_in = sub20[["t", "y", "x", "signal", "mean_intensity_bgsub"]].rename(columns={"t": "frame"})
    lt20 = LapTrack(cutoff=v_max**2, splitting_cutoff=r_div**2, gap_closing_cutoff=False)
    tdf20, sdf20, _ = lt20.predict_dataframe(
        lt20_in, coordinate_cols=["y", "x"], only_coordinate_cols=False
    )
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    tdf20.to_csv(EXAMPLES_DIR / "hela01_sub20_laptrack.csv", index=False)
    sdf20.to_csv(EXAMPLES_DIR / "hela01_sub20_laptrack_splits.csv", index=False)
    h2[["t", "y", "x", "track_id", "parent_track_id", "mean_intensity_bgsub"]].to_csv(
        EXAMPLES_DIR / "hela02_calib.csv", index=False
    )

    r_milp = audit_tracks(
        sub20,
        coord_cols=["y", "x"],
        automaton=switch_automaton(0, 1),
        division_inheritance="inherit",
        v_max=v_max,
        r_div=r_div,
        v_mean=2.0 * float(cal2["step_speed"]["mean"]),
        border_margin=border_margin,
        fov_bounds=fov_hela,
        allow_border_entry=True,
        allow_border_exit=True,
        allow_interior_entry=True,
        allow_interior_exit=True,
        allow_divisions=True,
        max_interior_entries=10,
        max_interior_exits=10,
        max_divisions=40,
        integer=True,
        construct=True,
        time_limit=20.0,
    )
    assert r_milp.exact_integer
    assert r_milp.lower_bound <= r_milp.reported_events <= r_milp.upper_bound
    print(
        f"  HeLa frames 0..20 switch(0->1) exact MILP+witnesses: GT={r_milp.reported_events}, "
        f"MILP=[{r_milp.lower_bound}, {r_milp.upper_bound}] "
        f"({r_milp.min_runtime_sec + r_milp.max_runtime_sec:.2f}s)"
    )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS_DIR / "showcase_ctc_mitosis.csv", index=False)
    return df_out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data_eck = ROOT / "data" / "eck2026"
    run_complete45_intervals(data_eck)
    run_all101_open_showcase(data_eck)
    run_ctc_hela_showcase()
    print("\nAll showcase benchmarks completed cleanly and passed exact invariants.")


if __name__ == "__main__":
    main()
