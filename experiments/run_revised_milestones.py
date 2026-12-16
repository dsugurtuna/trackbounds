"""Run revised Milestone 1 (independent/fixed/dense checks) and expanded Milestone 2 (noise & correlation)."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from automaton_graph import (  # noqa: E402
    count_returns_matrix,
    solve_graph_min_returns,
    verify_witness,
)
from biophysics import (  # noqa: E402
    anonymize_observations,
    audit_full_embryo_density,
    build_mrna_kinetics_graph,
    build_mrna_kinetics_graph_with_costs,
    build_velocity_graph,
    build_velocity_graph_with_costs,
    compute_true_velocities,
    load_eck_complete45,
    load_eck_independent_calibration,
    simulate_correlated_multigene,
    simulate_dense_embryo_tissue,
    verify_theorem1_counterexample,
)


def _load_baseline_automaton():
    path = ROOT / "baseline" / "her1_audit" / "automaton.py"
    spec = importlib.util.spec_from_file_location("baseline_automaton", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _solve_aggregate(sig: np.ndarray, gap: int) -> dict[str, float | bool]:
    automaton = _load_baseline_automaton()
    _, N = sig.shape
    k = sig.sum(axis=1)
    t0 = time.perf_counter()
    lp_lb = float(automaton.flow(k, k, N, gap=gap, integer=False))
    t_lp = time.perf_counter() - t0
    t1 = time.perf_counter()
    milp_obj = float(int(round(automaton.flow(k, k, N, gap=gap, integer=True))))
    t_milp = time.perf_counter() - t1
    return {
        "lp_lb": lp_lb,
        "milp_obj": milp_obj,
        "milp_lb": milp_obj,
        "milp_optimal": True,
        "runtime_lp": t_lp,
        "runtime_milp": t_milp,
    }


def _ceil_lb(val: float) -> int:
    if not np.isfinite(val):
        return 0
    return max(0, int(np.ceil(val - 1e-5)))


def _solve_lp_and_maybe_milp(
    shuf_sig: np.ndarray,
    edges: list[np.ndarray],
    gap: int,
    true_ret: int,
    edge_costs: list[np.ndarray] | None = None,
    cost_budget: float | None = None,
    milp_deg_thresh: float = 4.0,
    milp_time_limit: float = 15.0,
    construct_witness: bool = False,
) -> dict[str, float | int | bool]:
    res_lp = solve_graph_min_returns(
        shuf_sig,
        edges,
        gap=gap,
        integer=False,
        time_limit=45.0,
        edge_costs=edge_costs,
        cost_budget=cost_budget,
    )
    assert res_lp["success"], f"LP failed (status={res_lp['status']})"
    avg_deg = float(res_lp["n_edges_mean"])
    lp_lb = float(res_lp["obj"])
    rt_lp = float(res_lp["runtime_sec"])

    milp_obj = float("nan")
    milp_lb = float("nan")
    milp_opt = False
    rt_milp = 0.0
    if avg_deg <= milp_deg_thresh:
        res_milp = solve_graph_min_returns(
            shuf_sig,
            edges,
            gap=gap,
            integer=True,
            time_limit=milp_time_limit,
            construct=construct_witness,
            edge_costs=edge_costs,
            cost_budget=cost_budget,
        )
        milp_obj = float(res_milp["obj"])
        milp_lb = float(res_milp["lb"])
        milp_opt = bool(res_milp["success"])
        rt_milp = float(res_milp["runtime_sec"])
        if construct_witness and milp_opt and "paths_idx" in res_milp:
            verify_witness(
                shuf_sig,
                edges,
                res_milp["paths_idx"],
                gap=gap,
                expected_returns=int(round(milp_obj)),
                edge_costs=edge_costs,
                cost_budget=cost_budget,
            )

    int_lb = _ceil_lb(lp_lb)
    return {
        "avg_out_degree": avg_deg,
        "lp_lb": lp_lb,
        "int_lb": int_lb,
        "milp_obj": milp_obj,
        "milp_lb": milp_lb,
        "milp_optimal": milp_opt,
        "recovery_lp": lp_lb / max(true_ret, 1),
        "recovery_int_lb": int_lb / max(true_ret, 1),
        "recovery_milp": milp_obj / max(true_ret, 1) if np.isfinite(milp_obj) else float("nan"),
        "runtime_lp": rt_lp,
        "runtime_milp": rt_milp,
    }


def run_exp1a(c45: dict, cal: dict, out_dir: Path) -> pd.DataFrame:
    """Revised Exp 1A: strictly independent out-of-sample Hard L_inf vs Budgeted L_1."""
    sig = c45["signals"]
    scans = c45["scans"]
    dims = {
        "1D_AP_linear": c45["ap1d_linear"],
        "2D_YX": c45["pos2d"],
        "3D_ZYX": c45["pos3d"],
    }

    print("=== Independent Out-of-Sample Speed Calibration ===")
    for src_name in ("other56", "bg_mmc5"):
        print(f"  [{src_name}]")
        for dname in ("1D_AP_linear", "2D_YX", "3D_ZYX"):
            s = cal[src_name][dname]
            print(
                f"    {dname:13s}: n={s['n_steps']:6d} mean={s['mean']:.4f} "
                f"med={s['median']:.4f} p99={s['p99']:.4f} max={s['max']:.4f}"
            )

    shuf_sig, shuf_list, _ = anonymize_observations(
        sig, [dims["1D_AP_linear"], dims["2D_YX"], dims["3D_ZYX"]], seed=2026
    )
    shuf_dims = {
        "1D_AP_linear": shuf_list[0],
        "2D_YX": shuf_list[1],
        "3D_ZYX": shuf_list[2],
    }

    true_ret_map = {g: count_returns_matrix(sig.T, gap=g) for g in (1, 3)}
    agg_cache = {g: _solve_aggregate(shuf_sig, gap=g) for g in (1, 3)}
    n_steps = (sig.shape[0] - 1) * sig.shape[1]

    rows = []
    for dname in ("1D_AP_linear", "2D_YX", "3D_ZYX"):
        coords_anon = shuf_dims[dname]
        o56_max = cal["other56"][dname]["max"]
        o56_mean = cal["other56"][dname]["mean"]
        bg_max = cal["bg_mmc5"][dname]["max"]
        bg_mean = cal["bg_mmc5"][dname]["mean"]

        for gap in (1, 3):
            true_ret = true_ret_map[gap]
            agg = agg_cache[gap]

            # 1. Hard L_inf sweeps (other56_max * kappa + bg_mmc5_max)
            hard_specs = [(f"other56_max", k, o56_max * k) for k in (1.0, 1.25, 1.5, 2.0, 3.0)]
            hard_specs.append(("bg_mmc5_max", 1.0, bg_max))
            hard_specs.append(("other56_max", float("inf"), float("inf")))

            for src_label, kappa, v_lim in hard_specs:
                if np.isinf(kappa):
                    res = {
                        "avg_out_degree": float(sig.shape[1]),
                        "lp_lb": agg["lp_lb"],
                        "int_lb": _ceil_lb(float(agg["lp_lb"])),
                        "milp_obj": agg["milp_obj"],
                        "milp_lb": agg["milp_lb"],
                        "milp_optimal": True,
                        "recovery_lp": float(agg["lp_lb"]) / true_ret,
                        "recovery_int_lb": _ceil_lb(float(agg["lp_lb"])) / true_ret,
                        "recovery_milp": float(agg["milp_obj"]) / true_ret,
                        "runtime_lp": agg["runtime_lp"],
                        "runtime_milp": agg["runtime_milp"],
                    }
                else:
                    edges = build_velocity_graph(coords_anon, scans, v_lim)
                    res = _solve_lp_and_maybe_milp(
                        shuf_sig,
                        edges,
                        gap=gap,
                        true_ret=true_ret,
                        construct_witness=(dname == "3D_ZYX" and src_label == "other56_max" and kappa == 1.0),
                    )
                rows.append(
                    {
                        "dim": dname,
                        "gap": gap,
                        "constraint_type": "hard_Linf",
                        "cal_source": src_label,
                        "kappa": kappa,
                        "v_outer": v_lim,
                        "mean_budget": float("nan"),
                        "true_returns": true_ret,
                        **res,
                    }
                )

            # 2. Budgeted L_1 average-speed sweeps (outer = bg_mmc5_max)
            edges_out, costs_out = build_velocity_graph_with_costs(coords_anon, scans, bg_max)
            bud_specs = [("other56_mean", k, o56_mean * k) for k in (1.0, 1.1, 1.25, 1.5, 2.0)]
            bud_specs.append(("bg_mmc5_mean", 1.0, bg_mean))
            bud_specs.append(("other56_mean", float("inf"), float("inf")))

            for src_label, kappa, mean_lim in bud_specs:
                if np.isinf(kappa):
                    res = {
                        "avg_out_degree": float(sig.shape[1]),
                        "lp_lb": agg["lp_lb"],
                        "int_lb": _ceil_lb(float(agg["lp_lb"])),
                        "milp_obj": agg["milp_obj"],
                        "milp_lb": agg["milp_lb"],
                        "milp_optimal": True,
                        "recovery_lp": float(agg["lp_lb"]) / true_ret,
                        "recovery_int_lb": _ceil_lb(float(agg["lp_lb"])) / true_ret,
                        "recovery_milp": float(agg["milp_obj"]) / true_ret,
                        "runtime_lp": agg["runtime_lp"],
                        "runtime_milp": agg["runtime_milp"],
                    }
                else:
                    res = _solve_lp_and_maybe_milp(
                        shuf_sig,
                        edges_out,
                        gap=gap,
                        true_ret=true_ret,
                        edge_costs=costs_out,
                        cost_budget=mean_lim * n_steps,
                        construct_witness=(dname == "3D_ZYX" and src_label == "other56_mean" and kappa == 1.0),
                    )
                rows.append(
                    {
                        "dim": dname,
                        "gap": gap,
                        "constraint_type": "budgeted_L1",
                        "cal_source": src_label,
                        "kappa": kappa,
                        "v_outer": bg_max,
                        "mean_budget": mean_lim,
                        "true_returns": true_ret,
                        **res,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp1a_independent_bounds.csv", index=False)

    # Check 3D vs 2D under budgeted L_1 at other56_mean (kappa=1.0, gap=3)
    sub_b = df[
        (df["gap"] == 3)
        & (df["constraint_type"] == "budgeted_L1")
        & (df["cal_source"] == "other56_mean")
        & (df["kappa"] == 1.0)
    ].set_index("dim")
    print(
        f"[Exp1A Budgeted L1 k=1.0 gap=3] 3D={sub_b.loc['3D_ZYX', 'int_lb']}/40 "
        f"(LP={sub_b.loc['3D_ZYX', 'lp_lb']:.2f}) vs "
        f"2D={sub_b.loc['2D_YX', 'int_lb']}/40 (LP={sub_b.loc['2D_YX', 'lp_lb']:.2f}) vs "
        f"1D_lin={sub_b.loc['1D_AP_linear', 'int_lb']}/40"
    )
    assert sub_b.loc["3D_ZYX", "lp_lb"] >= sub_b.loc["2D_YX", "lp_lb"] - 1e-5
    return df


def run_exp1b(c45: dict, cal: dict, out_dir: Path) -> pd.DataFrame:
    """Fixed Exp 1B: hold physical speed limits strictly constant across temporal strides."""
    sig = c45["signals"]
    scans = c45["scans"]
    pos3d = c45["pos3d"]
    pos2d = c45["pos2d"]
    shuf_sig, [shuf_pos3d, shuf_pos2d], _ = anonymize_observations(
        sig, [pos3d, pos2d], seed=3037
    )

    c45_s1_max_3d = compute_true_velocities(pos3d, scans)["max"]
    o56_max_3d = cal["other56"]["3D_ZYX"]["max"]
    o56_mean_3d = cal["other56"]["3D_ZYX"]["mean"]
    bg_max_3d = cal["bg_mmc5"]["3D_ZYX"]["max"]
    o56_max_2d = cal["other56"]["2D_YX"]["max"]

    strides = [1, 2, 3, 4, 5, 6, 8]
    rows = []

    for stride in strides:
        sig_sub = sig[::stride]
        shuf_sig_sub = shuf_sig[::stride]
        scans_sub = scans[::stride]
        p3_sub = shuf_pos3d[::stride]
        p2_sub = shuf_pos2d[::stride]
        T_sub = len(scans_sub)
        N = sig_sub.shape[1]
        n_steps = (T_sub - 1) * N
        gaps = [1, 3] if T_sub >= 15 else [1]

        edges_3d_c45 = build_velocity_graph(p3_sub, scans_sub, c45_s1_max_3d)
        edges_3d_o56 = build_velocity_graph(p3_sub, scans_sub, o56_max_3d)
        edges_2d_o56 = build_velocity_graph(p2_sub, scans_sub, o56_max_2d)
        edges_3d_out, costs_3d_out = build_velocity_graph_with_costs(p3_sub, scans_sub, bg_max_3d)

        for gap in gaps:
            true_ret = count_returns_matrix(sig_sub.T, gap=gap)
            agg = _solve_aggregate(shuf_sig_sub, gap=gap)

            configs = [
                ("3D_c45_s1_max", "3D_ZYX", "hard_Linf", c45_s1_max_3d, float("nan"), edges_3d_c45, None, None),
                ("3D_other56_max", "3D_ZYX", "hard_Linf", o56_max_3d, float("nan"), edges_3d_o56, None, None),
                ("2D_other56_max", "2D_YX", "hard_Linf", o56_max_2d, float("nan"), edges_2d_o56, None, None),
                ("3D_other56_mean", "3D_ZYX", "budgeted_L1", bg_max_3d, o56_mean_3d, edges_3d_out, costs_3d_out, o56_mean_3d * n_steps),
            ]

            for label, dname, ctype, v_out, m_bud, edg, cst, c_tot in configs:
                res = _solve_lp_and_maybe_milp(
                    shuf_sig_sub, edg, gap=gap, true_ret=true_ret, edge_costs=cst, cost_budget=c_tot
                )
                rows.append(
                    {
                        "label": label,
                        "dim": dname,
                        "gap": gap,
                        "stride": stride,
                        "T_sub": T_sub,
                        "constraint_type": ctype,
                        "fixed_v_outer": v_out,
                        "fixed_mean_budget": m_bud,
                        "true_returns": true_ret,
                        **res,
                    }
                )

            # 1-gene aggregate baseline
            rows.append(
                {
                    "label": "baseline_1gene",
                    "dim": "1_gene",
                    "gap": gap,
                    "stride": stride,
                    "T_sub": T_sub,
                    "constraint_type": "unconstrained",
                    "fixed_v_outer": float("inf"),
                    "fixed_mean_budget": float("nan"),
                    "true_returns": true_ret,
                    "avg_out_degree": float(N),
                    "lp_lb": agg["lp_lb"],
                    "int_lb": _ceil_lb(float(agg["lp_lb"])),
                    "milp_obj": agg["milp_obj"],
                    "milp_lb": agg["milp_lb"],
                    "milp_optimal": True,
                    "recovery_lp": float(agg["lp_lb"]) / max(true_ret, 1),
                    "recovery_int_lb": _ceil_lb(float(agg["lp_lb"])) / max(true_ret, 1),
                    "recovery_milp": float(agg["milp_obj"]) / max(true_ret, 1),
                    "runtime_lp": agg["runtime_lp"],
                    "runtime_milp": agg["runtime_milp"],
                }
            )
        print(f"[Exp1B] stride={stride} (T={T_sub}) done")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp1b_fixed_speed_stride.csv", index=False)
    return df


def run_exp1c(data_dir: Path, c45: dict, cal: dict, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exp 1C: Full-embryo ~10,136-nucleus density audit + dense-tissue stress test."""
    c45_s1_max = compute_true_velocities(c45["pos3d"], c45["scans"])["max"]
    v_limits = {
        "c45_s1_max": c45_s1_max,
        "other56_max": cal["other56"]["3D_ZYX"]["max"],
        "bg_mmc5_max": cal["bg_mmc5"]["3D_ZYX"]["max"],
    }
    audit = audit_full_embryo_density(data_dir, c45, v_limits, strides=(1, 2, 3, 4, 5, 6))
    s = audit["summary"]
    print("=== Full-Embryo Density Audit ===")
    print(
        f"  Nuclei/frame: min={s['nuclei_per_frame_min']}, med={s['nuclei_per_frame_median']:.0f}, "
        f"max={s['nuclei_per_frame_max']}"
    )
    print(
        f"  3D NN spacing: full_embryo med={s['full_embryo_nn_dist_median']:.3f} (mean={s['full_embryo_nn_dist_mean']:.3f}) "
        f"vs isolated_45 med={s['isolated45_nn_dist_median']:.3f} (mean={s['isolated45_nn_dist_mean']:.3f})"
    )
    print(
        f"  Isolated-45 Hungarian: 3D={s['isolated45_hungarian_3d_correct']}/{s['total_links']} "
        f"({100*s['isolated45_hungarian_3d_acc']:.2f}%), 2D={s['isolated45_hungarian_2d_correct']}/{s['total_links']} "
        f"({100*s['isolated45_hungarian_2d_acc']:.2f}%)"
    )
    print(
        f"  Full-embryo 1-step NN accuracy: {s['full_embryo_1step_nn_correct']}/{s['total_links']} "
        f"({100*s['full_embryo_1step_nn_acc']:.2f}%)"
    )

    cand_rows = []
    for row in audit["candidate_rows"]:
        cand_rows.append({**row, **s})
    df_density = pd.DataFrame(cand_rows)
    df_density.to_csv(out_dir / "exp1c_full_embryo_density.csv", index=False)

    # Dense-tissue stress test (45 cells packed at full-embryo NN spacing = 7.101)
    o56_speeds = cal["other56"]["all_speeds_3d"]
    o56_max = cal["other56"]["3D_ZYX"]["max"]
    o56_mean = cal["other56"]["3D_ZYX"]["mean"]
    bg_max = cal["bg_mmc5"]["3D_ZYX"]["max"]
    true_ret = count_returns_matrix(c45["signals"].T, gap=3)
    n_steps = (c45["signals"].shape[0] - 1) * c45["signals"].shape[1]

    stress_rows = []
    for seed in (11, 22, 33):
        sim_d = simulate_dense_embryo_tissue(
            c45["signals"],
            c45["scans"],
            o56_speeds,
            nn_spacing=s["full_embryo_nn_dist_median"],
            seed=seed,
        )
        shuf_sig, [shuf_pos], _ = anonymize_observations(
            sim_d["signals"], [sim_d["pos3d"]], seed=500 + seed
        )

        # Hard L_inf (other56_max)
        edges_h = build_velocity_graph(shuf_pos, sim_d["scans"], o56_max)
        res_h = _solve_lp_and_maybe_milp(shuf_sig, edges_h, gap=3, true_ret=true_ret)
        stress_rows.append(
            {
                "seed": seed,
                "nn_dist_median": sim_d["nn_dist_median"],
                "true_speed_mean": sim_d["speed_stats"]["mean"],
                "true_speed_max": sim_d["speed_stats"]["max"],
                "constraint_type": "hard_Linf",
                "kappa": 1.0,
                "v_outer": o56_max,
                "mean_budget": float("nan"),
                "true_returns": true_ret,
                **res_h,
            }
        )

        # Budgeted L_1 (1.0, 1.15, 1.25 * other56_mean, outer = bg_mmc5_max)
        edges_b, costs_b = build_velocity_graph_with_costs(shuf_pos, sim_d["scans"], bg_max)
        for kappa in (1.0, 1.15, 1.25):
            mb = kappa * o56_mean
            res_b = _solve_lp_and_maybe_milp(
                shuf_sig,
                edges_b,
                gap=3,
                true_ret=true_ret,
                edge_costs=costs_b,
                cost_budget=mb * n_steps,
            )
            stress_rows.append(
                {
                    "seed": seed,
                    "nn_dist_median": sim_d["nn_dist_median"],
                    "true_speed_mean": sim_d["speed_stats"]["mean"],
                    "true_speed_max": sim_d["speed_stats"]["max"],
                    "constraint_type": "budgeted_L1",
                    "kappa": kappa,
                    "v_outer": bg_max,
                    "mean_budget": mb,
                    "true_returns": true_ret,
                    **res_b,
                }
            )
        print(
            f"[Exp1C Dense Seed {seed}] NN={sim_d['nn_dist_median']:.2f}, "
            f"Hard(o56_max) deg={res_h['avg_out_degree']:.2f} int_lb={res_h['int_lb']}/40"
        )

    df_stress = pd.DataFrame(stress_rows)
    df_stress.to_csv(out_dir / "exp1c_dense_tissue_stress.csv", index=False)
    return df_density, df_stress


def run_exp2a(out_dir: Path) -> pd.DataFrame:
    """Exp 2A: Observation noise sensitivity + Hard-Box vs Budgeted-L1 kinetic residual."""
    automaton = _load_baseline_automaton()
    N, T, gap = 40, 30, 3
    d_list = [0, 2, 4, 6, 8, 12, 16, 24]
    d_max = max(d_list)
    seeds = [11, 22, 33, 44, 55]
    gammas = [0.25, 0.50]
    noises = [0.0, 0.025, 0.05, 0.10, 0.15]
    n_steps = N * (T - 1)

    rows = []
    for gamma_dt in gammas:
        for obs_noise in noises:
            # Calibrate out-of-sample finite-sample UCB once per (gamma_dt, obs_noise) on N=400 cohort
            cal_stats: tuple[float, float] | None = None
            if gamma_dt == 0.25 and obs_noise in (0.05, 0.10, 0.15):
                cal_cohort = simulate_correlated_multigene(
                    N=400,
                    T=T,
                    d=d_max,
                    n_modules=d_max,
                    corr_strength=0.0,
                    gamma_dt=gamma_dt,
                    p_max=1.0,
                    obs_noise=obs_noise,
                    seed=9999,
                )
                decay = float(np.exp(-gamma_dt))
                delta_cal = cal_cohort["Y"][1:] - decay * cal_cohort["Y"][:-1]
                exc_cal = np.maximum(0.0, np.maximum(-delta_cal, delta_cal - 1.0))
                cal_stats = (float(exc_cal.mean()), float(exc_cal.std()))

            for seed in seeds:
                sim = simulate_correlated_multigene(
                    N=N,
                    T=T,
                    d=d_max,
                    n_modules=d_max,
                    corr_strength=0.0,
                    gamma_dt=gamma_dt,
                    p_max=1.0,
                    obs_noise=obs_noise,
                    seed=seed,
                )
                sig = sim["signals"]
                Y_full = sim["Y"]
                true_ret = int(sim["true_returns_gap3"])

                # Verify 1-gene unconstrained == 0 and Theorem 1 on d=24
                k_cnt = sig.sum(axis=1)
                r0, paths0, _ = automaton.flow(k_cnt, k_cnt, N, gap=gap, integer=True, construct=True)
                assert int(round(r0)) == 0
                if obs_noise == 0.0:
                    glued = verify_theorem1_counterexample(sig, Y_full, paths0, gap=gap, seed=seed)
                    assert glued["target_returns"] == 0

                shuf_sig, [shuf_Y], _ = anonymize_observations(sig, [Y_full], seed=1000 + seed)
                agg = _solve_aggregate(shuf_sig, gap=gap)

                for d in d_list:
                    if d == 0:
                        rows.append(
                            {
                                "N": N,
                                "gamma_dt": gamma_dt,
                                "obs_noise": obs_noise,
                                "seed": seed,
                                "d": 0,
                                "constraint_type": "hard_box",
                                "rho_single_emp": 1.0,
                                "d_star": float("inf"),
                                "mean_budget": float("nan"),
                                "true_returns": true_ret,
                                "avg_out_degree": float(N),
                                "lp_lb": agg["lp_lb"],
                                "int_lb": _ceil_lb(float(agg["lp_lb"])),
                                "milp_obj": agg["milp_obj"],
                                "milp_lb": agg["milp_lb"],
                                "milp_optimal": True,
                                "recovery_lp": float(agg["lp_lb"]) / true_ret,
                                "recovery_int_lb": _ceil_lb(float(agg["lp_lb"])) / true_ret,
                                "recovery_milp": float(agg["milp_obj"]) / true_ret,
                                "runtime_lp": agg["runtime_lp"],
                                "runtime_milp": agg["runtime_milp"],
                            }
                        )
                        continue

                    kin = build_mrna_kinetics_graph_with_costs(
                        shuf_Y[:, :, :d], gamma_dt=gamma_dt, p_max=1.0, outer_tol=sim["tol"]
                    )
                    res_h = _solve_lp_and_maybe_milp(
                        shuf_sig, kin["edges_per_step"], gap=gap, true_ret=true_ret
                    )
                    rows.append(
                        {
                            "N": N,
                            "gamma_dt": gamma_dt,
                            "obs_noise": obs_noise,
                            "seed": seed,
                            "d": d,
                            "constraint_type": "hard_box",
                            "rho_single_emp": kin["rho_single_emp"],
                            "d_star": kin["d_star"],
                            "mean_budget": float("nan"),
                            "true_returns": true_ret,
                            **res_h,
                        }
                    )

                    if cal_stats is not None and d in (4, 6, 8, 12, 16):
                        pop_mean, pop_std = cal_stats
                        se = pop_std / float(np.sqrt(N * (T - 1) * d / 2.0))
                        bud_mean = pop_mean + 4.0 * se
                        res_b = _solve_lp_and_maybe_milp(
                            shuf_sig,
                            kin["edges_per_step"],
                            gap=gap,
                            true_ret=true_ret,
                            edge_costs=kin["edge_costs"],
                            cost_budget=bud_mean * n_steps,
                        )
                        rows.append(
                            {
                                "N": N,
                                "gamma_dt": gamma_dt,
                                "obs_noise": obs_noise,
                                "seed": seed,
                                "d": d,
                                "constraint_type": "budgeted_L1",
                                "rho_single_emp": kin["rho_single_emp"],
                                "d_star": kin["d_star"],
                                "mean_budget": bud_mean,
                                "true_returns": true_ret,
                                **res_b,
                            }
                        )
            print(f"[Exp2A] gamma={gamma_dt}, noise={obs_noise} done (5 seeds)")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp2a_noise_sweep.csv", index=False)
    return df


def run_exp2b(out_dir: Path) -> pd.DataFrame:
    """Exp 2B: Correlated gene modules (d=16, N=40, gamma_dt=0.25)."""
    N, T, gap, gamma_dt, d = 40, 30, 3, 0.25, 16
    noises = [0.0, 0.05]
    modules_list = [2, 4, 8, 16]
    corrs = [0.0, 0.7, 0.9, 0.99]
    seeds = [11, 22, 33, 44, 55]

    rows = []
    for obs_noise in noises:
        for n_mod in modules_list:
            for corr in corrs:
                for seed in seeds:
                    sim = simulate_correlated_multigene(
                        N=N,
                        T=T,
                        d=d,
                        n_modules=n_mod,
                        corr_strength=corr,
                        gamma_dt=gamma_dt,
                        p_max=1.0,
                        obs_noise=obs_noise,
                        seed=seed,
                    )
                    sig = sim["signals"]
                    true_ret = int(sim["true_returns_gap3"])
                    shuf_sig, [shuf_Y], _ = anonymize_observations(
                        sig, [sim["Y"]], seed=2000 + seed
                    )
                    kin = build_mrna_kinetics_graph(
                        shuf_Y, gamma_dt=gamma_dt, p_max=1.0, tol=sim["tol"]
                    )
                    res = _solve_lp_and_maybe_milp(
                        shuf_sig, kin["edges_per_step"], gap=gap, true_ret=true_ret
                    )
                    rows.append(
                        {
                            "N": N,
                            "gamma_dt": gamma_dt,
                            "d": d,
                            "obs_noise": obs_noise,
                            "n_modules": n_mod,
                            "corr_strength": corr,
                            "seed": seed,
                            "rho_single_emp": kin["rho_single_emp"],
                            "true_returns": true_ret,
                            **res,
                        }
                    )
                print(f"[Exp2B] noise={obs_noise}, n_mod={n_mod}, corr={corr} done")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp2b_correlated_genes.csv", index=False)
    return df


def verify_all(
    df1a: pd.DataFrame,
    df1b: pd.DataFrame,
    df1c_stress: pd.DataFrame,
    df2a: pd.DataFrame,
    df2b: pd.DataFrame,
) -> None:
    """Assert finiteness, bound ordering, and monotonicity across all revised CSVs."""
    for name, df in [
        ("Exp1A", df1a),
        ("Exp1B", df1b),
        ("Exp1C_stress", df1c_stress),
        ("Exp2A", df2a),
        ("Exp2B", df2b),
    ]:
        assert len(df) > 0, f"{name} is empty"
        assert np.all(np.isfinite(df["lp_lb"])), f"{name} has non-finite lp_lb"
        assert np.all(df["lp_lb"] >= -1e-4), f"{name} has negative lp_lb"
        assert np.all(df["lp_lb"] <= df["true_returns"] + 1e-4), f"{name} lp_lb > true"
        opt = df[df["milp_optimal"]]
        if len(opt):
            assert np.all(opt["lp_lb"] - 1e-4 <= opt["milp_obj"])
            assert np.all(opt["milp_obj"] <= opt["true_returns"] + 1e-6)

    # Exp 1A monotonicity in kappa within each (dim, gap, constraint_type, cal_source)
    for (_, _, _, _), grp in df1a.groupby(["dim", "gap", "constraint_type", "cal_source"]):
        g = grp.sort_values("kappa")
        assert np.all(np.diff(g["lp_lb"].to_numpy()) <= 1e-4)

    # Exp 2A monotonicity in d within each (gamma_dt, obs_noise, seed, constraint_type)
    for (_, _, _, _), grp in df2a.groupby(["gamma_dt", "obs_noise", "seed", "constraint_type"]):
        g = grp.sort_values("d")
        assert np.all(np.diff(g["lp_lb"].to_numpy()) >= -1e-4)

    # Exp 2A monotonicity in noise within each (gamma_dt, d, seed, constraint_type)
    for (_, _, _, _), grp in df2a.groupby(["gamma_dt", "d", "seed", "constraint_type"]):
        g = grp.sort_values("obs_noise")
        assert np.all(np.diff(g["lp_lb"].to_numpy()) <= 1e-4)

    print("ALL REVISED SANITY AND MONOTONICITY CHECKS PASSED.")


def cleanup_stale_files(out_dir: Path) -> None:
    stale = [
        out_dir / "exp1a_her1_velocity_sweep.csv",
        out_dir / "exp1b_her1_stride_sweep.csv",
        out_dir / "exp2_multigene_phase_transition.csv",
        out_dir / "figures" / "fig2_multigene_phase_transition.png",
        ROOT / "experiments" / "run_milestones.py",
    ]
    for p in stale:
        if p.exists():
            p.unlink()
            print(f"Removed stale file: {p}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-m1",
        action="store_true",
        help="Load already-verified Milestone 1 CSVs from results/ and run Exp2A/Exp2B.",
    )
    args = parser.parse_args()

    data_dir = ROOT / "data" / "eck2026"
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.reuse_m1:
        df1a = pd.read_csv(out_dir / "exp1a_independent_bounds.csv")
        df1b = pd.read_csv(out_dir / "exp1b_fixed_speed_stride.csv")
        df1c_stress = pd.read_csv(out_dir / "exp1c_dense_tissue_stress.csv")
        assert (out_dir / "exp1c_full_embryo_density.csv").exists()
        print("Reusing verified Milestone 1 CSVs from results/.")
    else:
        c45 = load_eck_complete45(data_dir)
        cal = load_eck_independent_calibration(data_dir)
        df1a = run_exp1a(c45, cal, out_dir)
        df1b = run_exp1b(c45, cal, out_dir)
        _, df1c_stress = run_exp1c(data_dir, c45, cal, out_dir)

    df2a = run_exp2a(out_dir)
    df2b = run_exp2b(out_dir)

    verify_all(df1a, df1b, df1c_stress, df2a, df2b)
    cleanup_stale_files(out_dir)


if __name__ == "__main__":
    main()
