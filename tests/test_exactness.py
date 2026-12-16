"""Unit and exactness tests for graph flow solver, data loading, and Theorem 1."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
_HAS_ECK = (ROOT / "data" / "eck2026" / "mmc5.csv").exists()
sys.path.insert(0, str(ROOT / "src"))

from automaton_graph import (  # noqa: E402
    count_returns_matrix,
    solve_graph_min_returns,
    verify_witness,
)
from biophysics import (  # noqa: E402
    anonymize_observations,
    build_mrna_kinetics_graph,
    build_mrna_kinetics_graph_with_costs,
    build_velocity_graph,
    build_velocity_graph_with_costs,
    compute_true_velocities,
    load_eck_complete45,
    load_eck_independent_calibration,
    simulate_correlated_multigene,
    simulate_dense_embryo_tissue,
    simulate_multigene_birth_death,
    verify_theorem1_counterexample,
)


def _load_baseline_automaton():
    path = ROOT / "baseline" / "her1_audit" / "automaton.py"
    spec = importlib.util.spec_from_file_location("baseline_automaton", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _complete_edges(N: int, T: int) -> list[np.ndarray]:
    pairs = np.stack(
        np.meshgrid(np.arange(N, dtype=np.int32), np.arange(N, dtype=np.int32), indexing="ij"),
        axis=-1,
    ).reshape(-1, 2)
    return [pairs] * (T - 1)


def test_complete_graph_equivalence_random():
    automaton = _load_baseline_automaton()
    rng = np.random.default_rng(12345)
    for i in range(20):
        N = int(rng.integers(5, 16))
        T = int(rng.integers(6, 20))
        gap = 1 if i % 2 == 0 else 3
        sig = rng.integers(0, 2, size=(T, N), dtype=np.int8)
        edges = _complete_edges(N, T)
        k = sig.sum(axis=1)

        res_lp = solve_graph_min_returns(sig, edges, gap=gap, integer=False, time_limit=30.0)
        agg_lp = automaton.flow(k, k, N, gap=gap, integer=False)
        assert res_lp["success"]
        assert abs(res_lp["obj"] - agg_lp) < 1e-6

        if N <= 10 and T <= 12:
            res_ilp = solve_graph_min_returns(
                sig, edges, gap=gap, integer=True, time_limit=30.0, construct=True
            )
            agg_ilp = automaton.flow(k, k, N, gap=gap, integer=True)
            assert res_ilp["success"]
            assert abs(res_ilp["obj"] - agg_ilp) < 1e-6
            verify_witness(
                sig, edges, res_ilp["paths_idx"], gap=gap, expected_returns=int(round(res_ilp["obj"]))
            )


@pytest.mark.skipif(not _HAS_ECK, reason="Requires downloaded data/eck2026")
def test_complete45_complete_graph_and_identity_recovery():
    automaton = _load_baseline_automaton()
    data = load_eck_complete45(ROOT / "data" / "eck2026")
    sig = data["signals"]
    pos3d = data["pos3d"]
    scans = data["scans"]
    T, N = sig.shape
    assert (T, N) == (90, 45)

    # True counts check
    assert count_returns_matrix(sig.T, gap=1) == 41
    assert count_returns_matrix(sig.T, gap=3) == 40

    # Complete-graph LP equivalence on N=20, T=35 slice of complete45 (faster than full deg=45)
    sig_sub = sig[:35, :20]
    edges_sub_inf = build_velocity_graph(pos3d[:35, :20], scans[:35], float("inf"))
    k_sub = sig_sub.sum(axis=1)
    for gap in (1, 3):
        res_lp = solve_graph_min_returns(sig_sub, edges_sub_inf, gap=gap, integer=False, time_limit=30.0)
        agg_lp = automaton.flow(k_sub, k_sub, 20, gap=gap, integer=False)
        assert res_lp["success"]
        assert abs(res_lp["obj"] - agg_lp) < 1e-5

    # Full 90-frame complete45 aggregate check & fast velocity graph LP checks (kappa=1.0, 1.5, 2.0)
    k_full = sig.sum(axis=1)
    assert int(round(automaton.flow(k_full, k_full, N, gap=1, integer=True))) == 8
    assert int(round(automaton.flow(k_full, k_full, N, gap=3, integer=True))) == 3

    v_stats = compute_true_velocities(pos3d, scans)
    prev_lb = 40.0
    for kappa, expected_lp in [(1.0, 32.0), (1.5, 22.0), (2.0, 19.0)]:
        edges_k = build_velocity_graph(pos3d, scans, kappa * v_stats["max"])
        res_k = solve_graph_min_returns(sig, edges_k, gap=3, integer=False, time_limit=20.0)
        assert res_k["success"]
        assert abs(res_k["obj"] - expected_lp) < 1e-4
        assert res_k["obj"] <= prev_lb + 1e-5
        prev_lb = res_k["obj"]

    # Strict anonymization + identity-graph recovery
    shuf_sig, [shuf_pos3d], perms = anonymize_observations(sig, [pos3d], seed=99)
    inv_perms = np.argsort(perms, axis=1)
    true_edges = []
    for t in range(T - 1):
        u_idx = inv_perms[t, np.arange(N)]
        v_idx = inv_perms[t + 1, np.arange(N)]
        true_edges.append(np.column_stack((u_idx, v_idx)).astype(np.int32))

    for gap, expected_true in [(1, 41), (3, 40)]:
        res_true = solve_graph_min_returns(
            shuf_sig, true_edges, gap=gap, integer=True, construct=True, time_limit=30.0
        )
        assert res_true["success"]
        assert int(round(res_true["obj"])) == expected_true
        verify_witness(shuf_sig, true_edges, res_true["paths_idx"], gap=gap, expected_returns=expected_true)

    # Verify shuffling invariance with velocity graph at kappa = 1.0
    edges_unshuf = build_velocity_graph(pos3d, scans, v_stats["max"])
    edges_shuf = build_velocity_graph(shuf_pos3d, scans, v_stats["max"])
    res_u = solve_graph_min_returns(sig, edges_unshuf, gap=3, integer=False)
    res_s = solve_graph_min_returns(shuf_sig, edges_shuf, gap=3, integer=False)
    assert res_u["success"] and res_s["success"]
    assert abs(res_u["obj"] - res_s["obj"]) < 1e-5


@pytest.mark.skipif(not _HAS_ECK, reason="Requires downloaded data/eck2026")
def test_complete45_intermediate_witness():
    data = load_eck_complete45(ROOT / "data" / "eck2026")
    sig = data["signals"]
    pos3d = data["pos3d"]
    scans = data["scans"]
    shuf_sig, [shuf_pos3d], _ = anonymize_observations(sig, [pos3d], seed=2026)

    v_stats = compute_true_velocities(pos3d, scans)
    edges = build_velocity_graph(shuf_pos3d, scans, 1.15 * v_stats["max"])
    res = solve_graph_min_returns(
        shuf_sig, edges, gap=3, integer=True, time_limit=30.0, construct=True
    )
    assert res["success"]
    assert 0 <= int(round(res["obj"])) <= 40
    verify_witness(
        shuf_sig, edges, res["paths_idx"], gap=3, expected_returns=int(round(res["obj"]))
    )


@pytest.mark.parametrize("d", [0, 1, 5, 20])
def test_theorem1_unconstrained_extra_genes(d: int):
    automaton = _load_baseline_automaton()
    sim = simulate_multigene_birth_death(N=40, T=30, d=d, gamma_dt=0.35, seed=7)
    sig = sim["signals"]
    Y = sim["Y"]
    T, N = sig.shape
    assert sim["true_returns_gap3"] >= int(0.8 * N)

    k = sig.sum(axis=1)
    r_min, paths_target, _ = automaton.flow(k, k, N, gap=3, integer=True, construct=True)
    assert r_min == 0

    glued = verify_theorem1_counterexample(sig, Y, paths_target, gap=3, seed=11)
    assert glued["target_returns"] == 0

    # Also verify biophysical graph keeps true edges feasible
    if d > 0:
        kin = build_mrna_kinetics_graph(Y, gamma_dt=sim["gamma_dt"], p_max=sim["p_max"], tol=sim["tol"])
        assert kin["avg_out_degree"] >= 1.0 - 1e-9


def test_budgeted_lp_and_witness():
    # 1. Synthetic test: complete graph with edge costs forcing returns when budget is tight
    T, N = 6, 4
    sig = np.array(
        [
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 1, 0, 0],
            [1, 1, 0, 0],
        ],
        dtype=np.int8,
    )
    edges = _complete_edges(N, T)
    # Staying at the same cell index costs 0; switching cell indices costs 1.
    costs = [np.where(e[:, 0] == e[:, 1], 0.0, 1.0) for e in edges]

    # Budget = 0 forces identity paths (2 cells return: rows 0, 1)
    res0 = solve_graph_min_returns(
        sig, edges, gap=3, integer=True, construct=True, edge_costs=costs, cost_budget=0.0
    )
    assert res0["success"] and int(round(res0["obj"])) == 2
    verify_witness(
        sig, edges, res0["paths_idx"], gap=3, expected_returns=2, edge_costs=costs, cost_budget=0.0
    )

    # Large budget allows free switching (0 returns)
    res_inf = solve_graph_min_returns(
        sig, edges, gap=3, integer=True, construct=True, edge_costs=costs, cost_budget=100.0
    )
    assert res_inf["success"] and int(round(res_inf["obj"])) == 0
    verify_witness(
        sig, edges, res_inf["paths_idx"], gap=3, expected_returns=0, edge_costs=costs, cost_budget=100.0
    )

    if _HAS_ECK:
        # 2. Real complete45 budgeted LP monotonicity under independent other56_mean
        data_dir = ROOT / "data" / "eck2026"
        c45 = load_eck_complete45(data_dir)
        cal = load_eck_independent_calibration(data_dir)
        shuf_sig, [shuf_pos3d], _ = anonymize_observations(c45["signals"], [c45["pos3d"]], seed=77)
        edges_3d, costs_3d = build_velocity_graph_with_costs(
            shuf_pos3d, c45["scans"], cal["bg_mmc5"]["3D_ZYX"]["max"]
        )
        n_steps = (c45["signals"].shape[0] - 1) * c45["signals"].shape[1]
        mean_o56 = cal["other56"]["3D_ZYX"]["mean"]
        prev_lb = 40.0
        for mult in [1.0, 1.25, 2.0]:
            res_b = solve_graph_min_returns(
                shuf_sig,
                edges_3d,
                gap=3,
                integer=False,
                edge_costs=costs_3d,
                cost_budget=mult * mean_o56 * n_steps,
                time_limit=30.0,
            )
            assert res_b["success"]
            assert res_b["obj"] <= prev_lb + 1e-4
            prev_lb = res_b["obj"]
        assert prev_lb >= 3.0 - 1e-4


@pytest.mark.skipif(not _HAS_ECK, reason="Requires downloaded data/eck2026")
def test_linear_ap_speed_le_3d():
    c45 = load_eck_complete45(ROOT / "data" / "eck2026")
    v_ap_lin = compute_true_velocities(c45["ap1d_linear"], c45["scans"])
    v_3d = compute_true_velocities(c45["pos3d"], c45["scans"])
    assert v_ap_lin["max"] <= v_3d["max"] + 1e-9
    assert v_ap_lin["mean"] <= v_3d["mean"] + 1e-9


@pytest.mark.skipif(not _HAS_ECK, reason="Requires downloaded data/eck2026")
def test_independent_calibration_disjoint():
    data_dir = ROOT / "data" / "eck2026"
    c45 = load_eck_complete45(data_dir)
    cal = load_eck_independent_calibration(data_dir)
    assert set(cal["other56_ids"].tolist()).isdisjoint(set(c45["track_ids"].tolist()))

    for dname, key in [("1D_AP_linear", "ap1d_linear"), ("2D_YX", "pos2d"), ("3D_ZYX", "pos3d")]:
        c45_v = compute_true_velocities(c45[key], c45["scans"])
        o56_max = cal["other56"][dname]["max"]
        bg_max = cal["bg_mmc5"][dname]["max"]
        assert int(np.sum(c45_v["all_speeds"] > o56_max)) == 0
        assert int(np.sum(c45_v["all_speeds"] > bg_max)) == 0
        assert c45_v["mean"] <= cal["other56"][dname]["mean"] + 1e-9

    # Also verify dense-tissue simulation keeps realistic NN spacing and bounded speeds
    dense = simulate_dense_embryo_tissue(
        c45["signals"], c45["scans"], cal["other56"]["all_speeds_3d"], nn_spacing=7.101, seed=11
    )
    assert 5.5 <= dense["nn_dist_median"] <= 8.5
    assert dense["speed_stats"]["max"] <= cal["other56"]["3D_ZYX"]["max"] + 1e-9


@pytest.mark.parametrize("corr", [0.0, 0.7, 0.99])
@pytest.mark.parametrize("noise", [0.0, 0.05, 0.10])
def test_correlated_multigene_feasibility(corr: float, noise: float):
    sim = simulate_correlated_multigene(
        N=25, T=20, d=8, n_modules=4, corr_strength=corr, gamma_dt=0.25, obs_noise=noise, seed=19
    )
    kin = build_mrna_kinetics_graph_with_costs(
        sim["Y"], gamma_dt=sim["gamma_dt"], p_max=sim["p_max"], outer_tol=sim["tol"]
    )
    # Every true self-edge (u == u) must be present at every step
    for t, arr in enumerate(kin["edges_per_step"]):
        self_count = int(np.sum(arr[:, 0] == arr[:, 1]))
        assert self_count == 25, f"Missing true edge at step {t} for corr={corr}, noise={noise}"
    # Verify noiseless kinetic excess is zero
    if noise == 0.0:
        assert all(np.all(c <= 1e-12) for c in kin["edge_costs"] if len(c))

