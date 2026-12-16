"""Data loaders, out-of-sample calibration, biophysical transition graphs, and simulators."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from automaton_graph import count_returns_matrix

_SCALE_ZYX = np.array([1.0, 0.485, 0.485], dtype=np.float64)


def _load_baseline_source():
    """Import baseline/her1_audit/source.py without modifying the baseline folder."""
    src_path = Path(__file__).resolve().parent.parent / "baseline" / "her1_audit" / "source.py"
    spec = importlib.util.spec_from_file_location("baseline_her1_source", src_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load baseline source module at {src_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _project_onto_polyline(scaled_coords: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Compute closest-point arc-length projection onto a 3D polyline."""
    vec = np.diff(path, axis=0)
    seg_len = np.linalg.norm(vec, axis=1)
    offs = scaled_coords[:, None, :] - path[None, :-1, :]
    u = np.clip((vec * offs).sum(-1) / np.maximum(seg_len * seg_len, 1e-14), 0.0, 1.0)
    which = np.linalg.norm(offs - u[:, :, None] * vec[None, :, :], axis=2).argmin(-1)
    cum = np.r_[0.0, seg_len.cumsum()]
    return cum[which] + seg_len[which] * u[np.arange(len(scaled_coords)), which]


def _speed_summary(speeds: np.ndarray) -> dict[str, Any]:
    """Summarize 1D array of step speeds."""
    arr = np.asarray(speeds, dtype=np.float64).ravel()
    return {
        "n_steps": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "p99_9": float(np.quantile(arr, 0.999)),
        "max": float(np.max(arr)),
    }


def _compute_linear_ap_axis(axis_df: pd.DataFrame, ref_scan: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute fixed orthogonal 1D A-P principal axis from reference scan."""
    ref_df = axis_df.loc[axis_df.t.eq(int(ref_scan)), ["z", "y", "x"]]
    if len(ref_df) < 2:
        raise ValueError(f"Missing A-P axis curve at scan {ref_scan}")
    ref_path = ref_df.to_numpy(dtype=np.float64) * _SCALE_ZYX[None, :]
    origin = ref_path.mean(axis=0)
    _, _, vt = np.linalg.svd(ref_path - origin, full_matrices=False)
    dir_vec = vt[0].copy()
    if np.dot(dir_vec, ref_path[-1] - ref_path[0]) < 0.0:
        dir_vec = -dir_vec
    dir_vec /= np.linalg.norm(dir_vec)
    return origin, dir_vec


def load_eck_complete45(data_dir: Path | str) -> dict[str, Any]:
    """Load the complete45 panel (45 cells x 90 consecutive frames) from Eck et al. (2026)."""
    src = _load_baseline_source()
    src.build(Path(data_dir))
    first_frame, rr, cc = src.cohorts(90)
    assert first_frame == 8 and len(rr) == 45 and len(cc) == 90

    signals = src.Y[np.ix_(rr, cc)].T.astype(np.int8)
    assert signals.shape == (90, 45)
    assert np.all((signals == 0) | (signals == 1))

    scans = src.scans[cc].astype(np.int64)
    track_ids = src.ids[rr].astype(np.int64)

    T, N = signals.shape
    pos3d = np.zeros((T, N, 3), dtype=np.float64)
    ap1d = np.zeros((T, N, 1), dtype=np.float64)

    tr_indexed = src.tracks.set_index(["t", "track_id"])[["z", "y", "x"]]
    for t_idx, frame in enumerate(cc):
        coords_raw = tr_indexed.loc[
            [(int(frame), int(tid)) for tid in track_ids]
        ].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(coords_raw)):
            raise ValueError(f"Non-finite nuclear coordinate in complete45 at frame {frame}")

        scaled_coords = coords_raw * _SCALE_ZYX[None, :]
        pos3d[t_idx] = scaled_coords

        axis_df = src.axis.loc[src.axis.t.eq(int(scans[t_idx])), ["z", "y", "x"]]
        if len(axis_df) < 2:
            raise ValueError(f"Missing A-P axis curve at scan {scans[t_idx]}")
        path = axis_df.to_numpy(dtype=np.float64) * _SCALE_ZYX[None, :]
        ap1d[t_idx, :, 0] = _project_onto_polyline(scaled_coords, path)

    pos2d = pos3d[:, :, 1:].copy()
    ap_origin, ap_dir = _compute_linear_ap_axis(src.axis, int(scans[0]))
    ap1d_linear = ((pos3d - ap_origin[None, None, :]) @ ap_dir)[:, :, None]

    return {
        "signals": signals,
        "scans": scans,
        "pos3d": pos3d,
        "pos2d": pos2d,
        "ap1d": ap1d,
        "ap1d_linear": ap1d_linear,
        "ap_linear_origin": ap_origin,
        "ap_linear_dir": ap_dir,
        "track_ids": track_ids,
    }


def load_eck_independent_calibration(data_dir: Path | str) -> dict[str, Any]:
    """Compute strictly out-of-sample speed statistics disjoint from complete45."""
    data_path = Path(data_dir)
    src = _load_baseline_source()
    src.build(data_path)
    _, rr, cc = src.cohorts(90)
    c45_ids = set(src.ids[rr].astype(int).tolist())
    all101_ids = set(src.ids.astype(int).tolist())
    other56_ids = sorted(all101_ids - c45_ids)
    assert len(other56_ids) == 56 and set(other56_ids).isdisjoint(c45_ids)

    ap_origin, ap_dir = _compute_linear_ap_axis(src.axis, int(src.scans[cc[0]]))

    # 1. Other 56 curated tracks (consecutive frame pairs across the movie)
    tr_other = src.tracks[src.tracks["track_id"].isin(other56_ids)].sort_values(["track_id", "t"])
    t_arr = tr_other["t"].to_numpy(dtype=np.int64)
    id_arr = tr_other["track_id"].to_numpy(dtype=np.int64)
    pts_other = tr_other[["z", "y", "x"]].to_numpy(dtype=np.float64) * _SCALE_ZYX[None, :]
    m_other = (id_arr[1:] == id_arr[:-1]) & ((t_arr[1:] - t_arr[:-1]) == 1)
    dt_other = (src.scans[t_arr[1:][m_other]] - src.scans[t_arr[:-1][m_other]]).astype(np.float64)

    d3_other = np.linalg.norm(pts_other[1:][m_other] - pts_other[:-1][m_other], axis=1) / dt_other
    d2_other = np.linalg.norm(pts_other[1:, 1:][m_other] - pts_other[:-1, 1:][m_other], axis=1) / dt_other
    ap_other = (pts_other - ap_origin[None, :]) @ ap_dir
    d1_other = np.abs(ap_other[1:][m_other] - ap_other[:-1][m_other]) / dt_other

    # 2. Background mmc5 tracks disjoint from all 101 curated cells across frames 8..97
    mmc5 = pd.read_csv(data_path / "mmc5.csv")
    bg = mmc5[
        (~mmc5["track_id"].isin(all101_ids)) & (mmc5["t"].between(int(cc[0]), int(cc[-1])))
    ].sort_values(["track_id", "t"])
    bg_ids = set(bg["track_id"].unique().tolist())
    assert bg_ids.isdisjoint(all101_ids)

    bt = bg["t"].to_numpy(dtype=np.int64)
    bi = bg["track_id"].to_numpy(dtype=np.int64)
    pts_bg = bg[["z", "y", "x"]].to_numpy(dtype=np.float64) * _SCALE_ZYX[None, :]
    m_bg = (bi[1:] == bi[:-1]) & ((bt[1:] - bt[:-1]) == 1)
    dt_bg = (src.scans[bt[1:][m_bg]] - src.scans[bt[:-1][m_bg]]).astype(np.float64)

    d3_bg = np.linalg.norm(pts_bg[1:][m_bg] - pts_bg[:-1][m_bg], axis=1) / dt_bg
    d2_bg = np.linalg.norm(pts_bg[1:, 1:][m_bg] - pts_bg[:-1, 1:][m_bg], axis=1) / dt_bg
    ap_bg = (pts_bg - ap_origin[None, :]) @ ap_dir
    d1_bg = np.abs(ap_bg[1:][m_bg] - ap_bg[:-1][m_bg]) / dt_bg

    return {
        "other56_ids": np.array(other56_ids, dtype=np.int64),
        "other56": {
            "3D_ZYX": _speed_summary(d3_other),
            "2D_YX": _speed_summary(d2_other),
            "1D_AP_linear": _speed_summary(d1_other),
            "all_speeds_3d": d3_other,
        },
        "bg_mmc5": {
            "3D_ZYX": _speed_summary(d3_bg),
            "2D_YX": _speed_summary(d2_bg),
            "1D_AP_linear": _speed_summary(d1_bg),
        },
    }


def anonymize_observations(
    signals: np.ndarray,
    coords_list: Sequence[np.ndarray],
    seed: int = 0,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Independently shuffle observation order at every frame to enforce strict anonymity."""
    rng = np.random.default_rng(seed)
    sig = np.asarray(signals, dtype=np.int8)
    T, N = sig.shape
    perms = np.zeros((T, N), dtype=np.int64)
    shuf_sig = np.empty_like(sig)
    shuf_coords = [np.empty_like(np.asarray(c, dtype=np.float64)) for c in coords_list]

    for t in range(T):
        p = rng.permutation(N)
        perms[t] = p
        shuf_sig[t] = sig[t, p]
        for k, arr in enumerate(coords_list):
            shuf_coords[k][t] = np.asarray(arr, dtype=np.float64)[t, p]

    return shuf_sig, shuf_coords, perms


def compute_true_velocities(coords: np.ndarray, scans: np.ndarray) -> dict[str, Any]:
    """Compute true per-step nuclear speeds ||x_{t+1} - x_t||_2 / dt_t for aligned tracks."""
    pts = np.asarray(coords, dtype=np.float64)
    ts = np.asarray(scans, dtype=np.float64)
    dt = np.diff(ts)
    if np.any(dt <= 0):
        raise ValueError("scans must be strictly increasing")
    disp = np.linalg.norm(np.diff(pts, axis=0), axis=2)
    speeds = disp / dt[:, None]
    out = _speed_summary(speeds)
    out["all_speeds"] = speeds
    return out


def build_velocity_graph(
    coords: np.ndarray,
    scans: np.ndarray,
    v_max: float,
) -> list[np.ndarray]:
    """Build feasible per-step edges (u, v) where ||x_{t+1,v} - x_{t,u}||_2 <= v_max * dt."""
    edges, _ = build_velocity_graph_with_costs(coords, scans, v_max)
    return edges


def build_velocity_graph_with_costs(
    coords: np.ndarray,
    scans: np.ndarray,
    v_outer: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build feasible edges within v_outer * dt along with per-edge physical speeds."""
    pts = np.asarray(coords, dtype=np.float64)
    ts = np.asarray(scans, dtype=np.float64)
    T, N, _ = pts.shape
    dt = np.diff(ts)
    if np.any(dt <= 0):
        raise ValueError("scans must be strictly increasing")

    edges: list[np.ndarray] = []
    speeds_list: list[np.ndarray] = []
    if np.isinf(v_outer):
        all_pairs = np.stack(
            np.meshgrid(np.arange(N, dtype=np.int32), np.arange(N, dtype=np.int32), indexing="ij"),
            axis=-1,
        ).reshape(-1, 2)
        u_idx = all_pairs[:, 0]
        v_idx = all_pairs[:, 1]
        for t in range(T - 1):
            dist = np.linalg.norm(pts[t, u_idx] - pts[t + 1, v_idx], axis=1)
            edges.append(all_pairs)
            speeds_list.append(dist / dt[t])
        return edges, speeds_list

    for t in range(T - 1):
        diff = pts[t, :, None, :] - pts[t + 1, None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        u_idx, v_idx = np.nonzero(dist <= v_outer * dt[t] + 1e-12)
        edges.append(np.column_stack((u_idx, v_idx)).astype(np.int32))
        speeds_list.append((dist[u_idx, v_idx] / dt[t]).astype(np.float64))
    return edges, speeds_list


def audit_full_embryo_density(
    data_dir: Path | str,
    c45: dict[str, Any],
    v_limits_dict: dict[str, float],
    strides: Sequence[int] = (1, 2, 3, 4, 5, 6),
) -> dict[str, Any]:
    """Audit full ~10k-nucleus density, spacing, NN matching, and fixed-speed candidate degrees."""
    data_path = Path(data_dir)
    mmc5 = pd.read_csv(data_path / "mmc5.csv")
    sub = mmc5[mmc5["t"].between(8, 97)]

    scans = c45["scans"]
    pos3d = c45["pos3d"]
    pos2d = c45["pos2d"]
    tids45 = c45["track_ids"]
    T, N, _ = pos3d.shape

    by_t_pts: dict[int, np.ndarray] = {}
    by_t_tids: dict[int, np.ndarray] = {}
    counts = []
    for t_frame, grp in sub.groupby("t"):
        tf = int(t_frame)
        by_t_pts[tf] = grp[["z", "y", "x"]].to_numpy(dtype=np.float64) * _SCALE_ZYX[None, :]
        by_t_tids[tf] = grp["track_id"].to_numpy(dtype=np.int64)
        counts.append(len(grp))

    # Full-embryo vs isolated-45 NN distance and 1-step NN accuracy
    nn_full, nn_iso = [], []
    full_nn_correct = 0
    for idx in range(T):
        tf = 8 + idx
        tree_full = cKDTree(by_t_pts[tf])
        d_full, _ = tree_full.query(pos3d[idx], k=2)
        nn_full.append(d_full[:, 1])

        tree_iso = cKDTree(pos3d[idx])
        d_iso, _ = tree_iso.query(pos3d[idx], k=2)
        nn_iso.append(d_iso[:, 1])

        if idx < T - 1:
            tree_next = cKDTree(by_t_pts[tf + 1])
            _, nn_idx = tree_next.query(pos3d[idx], k=1)
            full_nn_correct += int(np.sum(by_t_tids[tf + 1][nn_idx] == tids45))

    # Isolated-45 Hungarian minimum-distance matching accuracy
    hung_3d, hung_2d = 0, 0
    total_links = (T - 1) * N
    for idx in range(T - 1):
        d3 = np.linalg.norm(pos3d[idx, :, None, :] - pos3d[idx + 1, None, :, :], axis=2)
        r3, c3 = linear_sum_assignment(d3)
        hung_3d += int(np.sum(r3 == c3))

        d2 = np.linalg.norm(pos2d[idx, :, None, :] - pos2d[idx + 1, None, :, :], axis=2)
        r2, c2 = linear_sum_assignment(d2)
        hung_2d += int(np.sum(r2 == c2))

    # Candidate counts per cell across fixed velocity thresholds and strides
    candidate_rows = []
    for stride in strides:
        idx_list = list(range(0, T, stride))
        for v_label, v_val in v_limits_dict.items():
            full_degs = []
            iso_degs = []
            for k in range(len(idx_list) - 1):
                i0, i1 = idx_list[k], idx_list[k + 1]
                dt = float(scans[i1] - scans[i0])
                r = float(v_val) * dt + 1e-12
                tree_next = cKDTree(by_t_pts[8 + i1])
                c_full = tree_next.query_ball_point(pos3d[i0], r=r, return_length=True)
                full_degs.append(np.mean(c_full))

                dist_iso = np.linalg.norm(pos3d[i0, :, None, :] - pos3d[i1, None, :, :], axis=2)
                iso_degs.append(float((dist_iso <= r).sum()) / N)

            candidate_rows.append(
                {
                    "v_label": v_label,
                    "v_limit_3d": float(v_val),
                    "stride": int(stride),
                    "T_sub": len(idx_list),
                    "full_embryo_mean_candidates": float(np.mean(full_degs)),
                    "isolated45_mean_candidates": float(np.mean(iso_degs)),
                }
            )

    summary = {
        "nuclei_per_frame_min": int(np.min(counts)),
        "nuclei_per_frame_median": float(np.median(counts)),
        "nuclei_per_frame_max": int(np.max(counts)),
        "full_embryo_nn_dist_median": float(np.median(nn_full)),
        "full_embryo_nn_dist_mean": float(np.mean(nn_full)),
        "isolated45_nn_dist_median": float(np.median(nn_iso)),
        "isolated45_nn_dist_mean": float(np.mean(nn_iso)),
        "isolated45_hungarian_3d_correct": hung_3d,
        "isolated45_hungarian_2d_correct": hung_2d,
        "full_embryo_1step_nn_correct": full_nn_correct,
        "total_links": total_links,
        "isolated45_hungarian_3d_acc": hung_3d / total_links,
        "isolated45_hungarian_2d_acc": hung_2d / total_links,
        "full_embryo_1step_nn_acc": full_nn_correct / total_links,
    }
    return {"summary": summary, "candidate_rows": candidate_rows}


def simulate_dense_embryo_tissue(
    c45_signals: np.ndarray,
    c45_scans: np.ndarray,
    other56_speeds_3d: np.ndarray,
    nn_spacing: float = 7.101,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate 45 cells packed at full-embryo NN spacing with empirical other56 3D speeds."""
    rng = np.random.default_rng(seed)
    sig = np.asarray(c45_signals, dtype=np.int8)
    scans = np.asarray(c45_scans, dtype=np.int64)
    T, N = sig.shape
    assert N == 45

    gx, gy, gz = np.meshgrid(np.arange(5), np.arange(3), np.arange(3), indexing="ij")
    anchors = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())).astype(np.float64) * nn_spacing
    dt = np.diff(scans).astype(np.float64)
    total_steps = (T - 1) * N
    q_probs = (np.arange(total_steps, dtype=np.float64) + 0.5) / total_steps
    speed_pool = rng.permutation(np.quantile(other56_speeds_3d, q_probs))

    pos3d = np.zeros((T, N, 3), dtype=np.float64)
    pos3d[0] = anchors.copy()
    cursor = 0

    for t in range(T - 1):
        sampled_speeds = speed_pool[cursor : cursor + N]
        cursor += N

        rand_dir = rng.normal(size=(N, 3))
        rand_dir /= np.maximum(np.linalg.norm(rand_dir, axis=1, keepdims=True), 1e-12)
        tether = (anchors - pos3d[t]) / nn_spacing

        dists, idx = cKDTree(pos3d[t]).query(pos3d[t], k=2)
        nn_dist = dists[:, 1]
        nn_vec = pos3d[t] - pos3d[t, idx[:, 1]]
        nn_vec /= np.maximum(np.linalg.norm(nn_vec, axis=1, keepdims=True), 1e-12)
        repulsion = np.where((nn_dist < nn_spacing)[:, None], nn_vec, 0.0)

        dirs = 0.35 * rand_dir + 0.30 * tether + 0.55 * repulsion
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        pos3d[t + 1] = pos3d[t] + dirs * (sampled_speeds * dt[t])[:, None]

    nn_dists = []
    for t in range(T):
        dd, _ = cKDTree(pos3d[t]).query(pos3d[t], k=2)
        nn_dists.append(dd[:, 1])

    v_stats = compute_true_velocities(pos3d, scans)
    return {
        "signals": sig.copy(),
        "scans": scans.copy(),
        "pos3d": pos3d,
        "nn_dist_median": float(np.median(nn_dists)),
        "nn_dist_mean": float(np.mean(nn_dists)),
        "speed_stats": v_stats,
    }


def _generate_asynchronous_target(N: int, T: int, rng: np.random.Generator) -> np.ndarray:
    """Generate asynchronous periodic target gene signals with flat population mean."""
    period = 10
    on_width = 4
    base_phases = (np.arange(N) * period) // N
    jitter = rng.integers(-1, 2, size=N)
    phases = (base_phases[rng.permutation(N)] + jitter) % period

    t_vals = np.arange(T)[:, None]
    signals = (((t_vals + phases[None, :]) % period) < on_width).astype(np.int8)
    flip_off = (signals == 1) & (rng.random((T, N)) < 0.03)
    signals[flip_off] = 0
    return signals


def simulate_multigene_birth_death(
    N: int,
    T: int,
    d: int,
    gamma_dt: float = 0.35,
    p_max: float = 1.0,
    obs_noise: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate asynchronous target bursting plus d independent stationary mRNA genes."""
    return simulate_correlated_multigene(
        N=N,
        T=T,
        d=d,
        n_modules=max(1, d),
        corr_strength=0.0,
        gamma_dt=gamma_dt,
        p_max=p_max,
        obs_noise=obs_noise,
        seed=seed,
    )


def simulate_correlated_multigene(
    N: int,
    T: int,
    d: int,
    n_modules: int,
    corr_strength: float = 0.0,
    gamma_dt: float = 0.25,
    p_max: float = 1.0,
    obs_noise: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate asynchronous target plus d correlated mRNA genes grouped into n_modules."""
    if not (0.0 <= corr_strength <= 1.0):
        raise ValueError(f"corr_strength must be in [0, 1], got {corr_strength}")
    if d > 0 and n_modules < 1:
        raise ValueError(f"n_modules must be >= 1 when d > 0, got {n_modules}")

    rng = np.random.default_rng(seed)
    signals = _generate_asynchronous_target(N, T, rng)

    decay = float(np.exp(-gamma_dt))
    burn_in = 60
    Y_true = np.zeros((T, N, d), dtype=np.float64)
    if d > 0:
        module_ids = np.arange(d) % n_modules

        def _draw_burst() -> np.ndarray:
            u_ind = rng.uniform(0.0, p_max, size=(N, d))
            if corr_strength == 0.0:
                return u_ind
            u_mod = rng.uniform(0.0, p_max, size=(N, n_modules))
            return (1.0 - corr_strength) * u_ind + corr_strength * u_mod[:, module_ids]

        cur = np.zeros((N, d), dtype=np.float64)
        for _ in range(burn_in):
            cur = decay * cur + _draw_burst()
        Y_true[0] = cur
        for t in range(T - 1):
            cur = decay * cur + _draw_burst()
            Y_true[t + 1] = cur

    if obs_noise > 0.0 and d > 0:
        Y_obs = Y_true + rng.uniform(-obs_noise, obs_noise, size=Y_true.shape)
        tol = (1.0 + decay) * obs_noise + 1e-9
    else:
        Y_obs = Y_true.copy()
        tol = 1e-9

    return {
        "signals": signals,
        "Y": Y_obs,
        "Y_true": Y_true,
        "gamma_dt": float(gamma_dt),
        "p_max": float(p_max),
        "obs_noise": float(obs_noise),
        "n_modules": int(n_modules),
        "corr_strength": float(corr_strength),
        "tol": float(tol),
        "true_returns_gap3": count_returns_matrix(signals.T, gap=3),
    }


def compute_true_kinetic_excess(Y: np.ndarray, gamma_dt: float, p_max: float) -> float:
    """Compute mean aligned-cell kinetic box excess max(0, -delta, delta - p_max)."""
    arr = np.asarray(Y, dtype=np.float64)
    if arr.shape[2] == 0:
        return 0.0
    decay = float(np.exp(-gamma_dt))
    delta = arr[1:] - decay * arr[:-1]
    excess = np.maximum(0.0, np.maximum(-delta, delta - p_max))
    return float(np.mean(excess))


def build_mrna_kinetics_graph_with_costs(
    Y: np.ndarray,
    gamma_dt: float,
    p_max: float,
    outer_tol: float = 1e-9,
) -> dict[str, Any]:
    """Build feasible mRNA kinetics graph plus per-edge mean kinetic residual cost."""
    arr = np.asarray(Y, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D Y array (T, N, d), got shape {arr.shape}")
    T, N, d = arr.shape
    decay = float(np.exp(-gamma_dt))

    if d == 0:
        all_pairs = np.stack(
            np.meshgrid(np.arange(N, dtype=np.int32), np.arange(N, dtype=np.int32), indexing="ij"),
            axis=-1,
        ).reshape(-1, 2)
        edges = [all_pairs] * (T - 1)
        costs = [np.zeros(len(all_pairs), dtype=np.float64)] * (T - 1)
        return {
            "edges_per_step": edges,
            "edge_costs": costs,
            "avg_out_degree": float(N),
            "avg_impostor_degree": float(N - 1),
            "rho_single_emp": 1.0,
            "d_star": float("inf"),
        }

    edges: list[np.ndarray] = []
    costs: list[np.ndarray] = []
    total_edges = 0
    single_gene_impostors = 0
    for t in range(T - 1):
        delta = arr[t + 1, None, :, :] - decay * arr[t, :, None, :]
        ok_per_gene = (delta >= -outer_tol) & (delta <= p_max + outer_tol)
        single_gene_impostors += int(ok_per_gene.sum()) - d * N
        feasible = np.all(ok_per_gene, axis=2)
        u_idx, v_idx = np.nonzero(feasible)
        edges.append(np.column_stack((u_idx, v_idx)).astype(np.int32))
        excess = np.maximum(0.0, np.maximum(-delta, delta - p_max))
        costs.append(excess.mean(axis=2)[u_idx, v_idx].astype(np.float64))
        total_edges += len(u_idx)

    avg_deg = total_edges / ((T - 1) * N)
    avg_impostor_deg = max(0.0, avg_deg - 1.0)
    rho_single_emp = max(0.0, single_gene_impostors / ((T - 1) * d * N * (N - 1)))
    if 0.0 < rho_single_emp < 1.0:
        d_star = float(np.log(N) / np.log(1.0 / rho_single_emp))
    else:
        d_star = float("inf")

    return {
        "edges_per_step": edges,
        "edge_costs": costs,
        "avg_out_degree": float(avg_deg),
        "avg_impostor_degree": float(avg_impostor_deg),
        "rho_single_emp": float(rho_single_emp),
        "d_star": d_star,
    }


def build_mrna_kinetics_graph(
    Y: np.ndarray,
    gamma_dt: float,
    p_max: float,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Build feasible transition graph under mRNA decay/synthesis bounds 0 <= Y' - e^{-g} Y <= p_max."""
    res = build_mrna_kinetics_graph_with_costs(Y, gamma_dt=gamma_dt, p_max=p_max, outer_tol=tol)
    res.pop("edge_costs", None)
    return res


def verify_theorem1_counterexample(
    signals_target: np.ndarray,
    Y_aux: np.ndarray,
    paths_target: np.ndarray,
    gap: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Glue any marginal-matching target trajectories to unconstrained auxiliary snapshots (Theorem 1)."""
    rng = np.random.default_rng(seed)
    sig = np.asarray(signals_target, dtype=np.int8)
    Y = np.asarray(Y_aux, dtype=np.float64)
    paths = np.asarray(paths_target, dtype=np.int8)
    T, N = sig.shape
    if paths.shape != (N, T):
        raise ValueError(f"Expected paths_target shape {(N, T)}, got {paths.shape}")
    if Y.shape[:2] != (T, N):
        raise ValueError(f"Expected Y_aux prefix shape {(T, N)}, got {Y.shape}")
    d = Y.shape[2] if Y.ndim == 3 else 0

    Y_glued = np.zeros((N, T, d), dtype=np.float64)
    for t in range(T):
        if not np.array_equal(np.sort(paths[:, t]), np.sort(sig[t])):
            raise ValueError(f"Target marginals mismatch at frame {t}")
        for val in (0, 1):
            row_idx = np.flatnonzero(paths[:, t] == val)
            obs_idx = rng.permutation(np.flatnonzero(sig[t] == val))
            if d > 0:
                Y_glued[row_idx, t, :] = Y[t, obs_idx, :]

        if d > 0:
            orig_joint = np.column_stack((sig[t].astype(np.float64), Y[t]))
            glued_joint = np.column_stack((paths[:, t].astype(np.float64), Y_glued[:, t, :]))
            orig_sorted = orig_joint[np.lexsort(orig_joint.T[::-1])]
            glued_sorted = glued_joint[np.lexsort(glued_joint.T[::-1])]
            if not np.allclose(orig_sorted, glued_sorted, atol=1e-12):
                raise AssertionError(f"Joint snapshot mismatch at frame {t}")

    return {
        "Y_glued": Y_glued,
        "target_returns": count_returns_matrix(paths, gap=gap),
    }
