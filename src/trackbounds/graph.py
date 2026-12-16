"""Physical open-population graph construction and out-of-sample kinematics calibration."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from trackbounds.automata import _normalize_parent_id
from trackbounds.solver import OpenTrackingGraph


def infer_fov_bounds(coords_list: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Infer global [min, max] coordinate box across all non-empty frames."""
    non_empty = [np.asarray(c, dtype=np.float64) for c in coords_list if len(c) > 0]
    if not non_empty:
        raise ValueError("Cannot infer FOV bounds from empty coordinate frames")
    stacked = np.vstack(non_empty)
    return stacked.min(axis=0), stacked.max(axis=0)


def compute_border_mask(
    coords_list: Sequence[np.ndarray],
    fov_bounds: tuple[np.ndarray, np.ndarray],
    border_margin: float | Sequence[float] | np.ndarray,
) -> list[np.ndarray]:
    """Flag detections within border_margin of any boundary of fov_bounds."""
    lo = np.asarray(fov_bounds[0], dtype=np.float64).ravel()
    hi = np.asarray(fov_bounds[1], dtype=np.float64).ravel()
    margin = np.asarray(border_margin, dtype=np.float64)
    masks: list[np.ndarray] = []
    for pts in coords_list:
        arr = np.asarray(pts, dtype=np.float64)
        if len(arr) == 0:
            masks.append(np.zeros(0, dtype=bool))
            continue
        near_lo = (arr - lo[None, :]) <= margin
        near_hi = (hi[None, :] - arr) <= margin
        masks.append(np.any(near_lo | near_hi, axis=1))
    return masks


def _summarize_1d(arr: np.ndarray) -> dict[str, Any]:
    if len(arr) == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }


def calibrate_from_tracks(
    tracks_df: pd.DataFrame,
    coord_cols: Sequence[str],
    frame_col: str = "t",
    track_col: str = "track_id",
    parent_col: str = "parent_track_id",
    time_col: str | None = None,
    fov_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    border_margin: float | Sequence[float] | None = None,
) -> dict[str, Any]:
    """Calibrate step speeds, gap speeds, divisions, and border depth from labeled tracks."""
    if len(tracks_df) == 0:
        raise ValueError("Cannot calibrate from empty DataFrame")

    df = tracks_df.sort_values([track_col, frame_col], kind="mergesort")
    t_vals = df[frame_col].to_numpy(dtype=np.int64)
    if time_col is not None and time_col in df.columns:
        times = df[time_col].to_numpy(dtype=np.float64)
    else:
        times = t_vals.astype(np.float64)

    pts = df[list(coord_cols)].to_numpy(dtype=np.float64)
    if fov_bounds is None:
        fov_lo = pts.min(axis=0)
        fov_hi = pts.max(axis=0)
    else:
        fov_lo = np.asarray(fov_bounds[0], dtype=np.float64)
        fov_hi = np.asarray(fov_bounds[1], dtype=np.float64)

    tids = df[track_col].to_numpy(dtype=np.int64)
    has_parent = parent_col in df.columns
    parents_raw = df[parent_col].to_numpy() if has_parent else None

    min_frame = int(t_vals.min())
    max_frame = int(t_vals.max())

    # 1. Intra-track consecutive and gap steps.
    same_tid = tids[1:] == tids[:-1]
    dt_frames = t_vals[1:] - t_vals[:-1]
    dt_phys = times[1:] - times[:-1]
    dists = np.linalg.norm(pts[1:] - pts[:-1], axis=1)

    m_consec = same_tid & (dt_frames == 1)
    m_gap = same_tid & (dt_frames >= 2)
    step_speeds = dists[m_consec] / dt_phys[m_consec]
    gap_speeds = dists[m_gap] / dt_phys[m_gap]
    gap_lengths = dt_frames[m_gap]

    # 2. Lineage structure (entries, exits, divisions, border distances).
    uniq_tids, start_idx, counts = np.unique(tids, return_index=True, return_counts=True)
    order = np.argsort(start_idx)
    uniq_tids = uniq_tids[order]
    start_idx = start_idx[order]
    counts = counts[order]

    track_ends: dict[int, tuple[int, float, np.ndarray]] = {}
    track_starts: dict[int, tuple[int, float, np.ndarray, int | None]] = {}
    children_map: dict[int, list[int]] = {}
    track_set = set(uniq_tids.tolist())

    for tid_val, s_i, cnt in zip(uniq_tids.tolist(), start_idx.tolist(), counts.tolist()):
        e_i = s_i + cnt - 1
        pid = _normalize_parent_id(parents_raw[s_i]) if parents_raw is not None else None
        if pid is not None and (pid == tid_val or pid not in track_set):
            pid = None
        track_starts[tid_val] = (int(t_vals[s_i]), float(times[s_i]), pts[s_i], pid)
        track_ends[tid_val] = (int(t_vals[e_i]), float(times[e_i]), pts[e_i])
        if pid is not None:
            children_map.setdefault(pid, []).append(tid_val)

    div_dists: list[float] = []
    div_speeds: list[float] = []
    entry_border_dists: list[float] = []
    exit_border_dists: list[float] = []
    n_divisions = 0
    n_entries = 0
    n_exits = 0

    for tid_val in uniq_tids.tolist():
        t0, tm0, p0, pid = track_starts[tid_val]
        if pid is None:
            if t0 > min_frame:
                n_entries += 1
                bdist = float(np.min(np.minimum(p0 - fov_lo, fov_hi - p0)))
                entry_border_dists.append(bdist)
        else:
            tp, tmp, pp = track_ends[pid]
            dt_p = float(tm0 - tmp)
            d_div = float(np.linalg.norm(p0 - pp))
            div_dists.append(d_div)
            if dt_p > 0:
                div_speeds.append(d_div / dt_p)

        t1, _, p1 = track_ends[tid_val]
        kids = children_map.get(tid_val, [])
        if len(kids) == 0:
            if t1 < max_frame:
                n_exits += 1
                bdist = float(np.min(np.minimum(p1 - fov_lo, fov_hi - p1)))
                exit_border_dists.append(bdist)
        elif len(kids) == 2:
            n_divisions += 1

    entry_b_arr = np.array(entry_border_dists, dtype=np.float64)
    exit_b_arr = np.array(exit_border_dists, dtype=np.float64)

    out: dict[str, Any] = {
        "n_frames": int(len(np.unique(t_vals))),
        "n_tracks": int(len(uniq_tids)),
        "fov_bounds": (fov_lo, fov_hi),
        "step_speed": _summarize_1d(step_speeds),
        "gap_speed": _summarize_1d(gap_speeds),
        "n_gaps": int(np.sum(m_gap)),
        "max_gap_frames": int(np.max(gap_lengths)) if len(gap_lengths) else 0,
        "n_divisions": int(n_divisions),
        "div_dist": _summarize_1d(np.array(div_dists, dtype=np.float64)),
        "div_speed": _summarize_1d(np.array(div_speeds, dtype=np.float64)),
        "n_entries": int(n_entries),
        "n_exits": int(n_exits),
        "entry_border_dist": _summarize_1d(entry_b_arr),
        "exit_border_dist": _summarize_1d(exit_b_arr),
    }

    if border_margin is not None:
        bm = np.asarray(border_margin, dtype=np.float64)
        all_en = np.array([track_starts[tid][2] for tid in uniq_tids if track_starts[tid][3] is None and track_starts[tid][0] > min_frame])
        all_ex = np.array([track_ends[tid][2] for tid in uniq_tids if len(children_map.get(tid, [])) == 0 and track_ends[tid][0] < max_frame])
        if len(all_en):
            en_brd = np.any(((all_en - fov_lo) <= bm) | ((fov_hi - all_en) <= bm), axis=1)
            out["border_entries"] = int(en_brd.sum())
            out["interior_entries"] = int((~en_brd).sum())
        else:
            out["border_entries"] = 0
            out["interior_entries"] = 0
        if len(all_ex):
            ex_brd = np.any(((all_ex - fov_lo) <= bm) | ((fov_hi - all_ex) <= bm), axis=1)
            out["border_exits"] = int(ex_brd.sum())
            out["interior_exits"] = int((~ex_brd).sum())
        else:
            out["border_exits"] = 0
            out["interior_exits"] = 0

    return out


def build_open_velocity_graph(
    df: pd.DataFrame,
    coord_cols: Sequence[str],
    signal_col: str = "signal",
    frame_col: str = "t",
    v_max: float = float("inf"),
    r_div: float | None = None,
    v_div_max: float | None = None,
    max_gap: int = 1,
    v_gap_max: float | None = None,
    border_margin: float | Sequence[float] | None = None,
    fov_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    allow_border_entry: bool = True,
    allow_border_exit: bool = True,
    allow_interior_entry: bool = False,
    allow_interior_exit: bool = False,
    allow_divisions: bool = False,
    time_col: str | None = None,
    shuffle_seed: int | None = None,
) -> tuple[OpenTrackingGraph, pd.DataFrame]:
    """Build an OpenTrackingGraph from unlabeled detections while preserving physical dt."""
    if max_gap < 1:
        raise ValueError(f"max_gap must be >= 1, got {max_gap}")
    if len(df) == 0:
        empty_graph = OpenTrackingGraph([], {}, [], [], [], [], [], [])
        return empty_graph, df.copy()

    work = df.copy()
    work["_orig_row_id"] = np.arange(len(work), dtype=np.int64)
    uniq_frames = np.sort(work[frame_col].unique())
    T = len(uniq_frames)
    frame_to_idx = {int(f): i for i, f in enumerate(uniq_frames.tolist())}
    work["_t_idx"] = work[frame_col].map(frame_to_idx).astype(np.int64)

    # Physical timestamp per frame index (preserves stride dt even when subsampled).
    time_values = np.zeros(T, dtype=np.float64)
    if time_col is not None and time_col in work.columns:
        for i, f in enumerate(uniq_frames.tolist()):
            t_sub = work.loc[work["_t_idx"] == i, time_col].to_numpy(dtype=np.float64)
            time_values[i] = float(t_sub[0])
    else:
        time_values = uniq_frames.astype(np.float64)
    if np.any(np.diff(time_values) <= 0):
        raise ValueError("Frame timestamps must be strictly increasing")

    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    coords_list: list[np.ndarray] = []
    signals_list: list[np.ndarray] = []
    indexed_parts: list[pd.DataFrame] = []

    coord_col_list = list(coord_cols)
    for t_idx in range(T):
        sub = work.loc[work["_t_idx"] == t_idx].copy()
        if rng is not None and len(sub) > 1:
            perm = rng.permutation(len(sub))
            sub = sub.iloc[perm]
        sub = sub.reset_index(drop=True)
        sub["det_idx"] = np.arange(len(sub), dtype=np.int64)
        pts = sub[coord_col_list].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(pts)):
            raise ValueError(f"Non-finite coordinates at frame {uniq_frames[t_idx]}")
        sigs = sub[signal_col].to_numpy(dtype=np.int32)
        coords_list.append(pts)
        signals_list.append(sigs)
        indexed_parts.append(sub)

    indexed_df = pd.concat(indexed_parts, ignore_index=True)

    # Border classification for open boundaries.
    if border_margin is not None:
        bounds = fov_bounds if fov_bounds is not None else infer_fov_bounds(coords_list)
        border_masks = compute_border_mask(coords_list, bounds, border_margin)
    else:
        border_masks = [np.zeros(len(c), dtype=bool) for c in coords_list]

    entry_allowed: list[np.ndarray] = []
    entry_is_border: list[np.ndarray] = []
    exit_allowed: list[np.ndarray] = []
    exit_is_border: list[np.ndarray] = []
    for t_idx in range(T):
        nt = len(coords_list[t_idx])
        brd = border_masks[t_idx]
        entry_is_border.append(brd)
        exit_is_border.append(brd)
        if t_idx == 0:
            entry_allowed.append(np.ones(nt, dtype=bool))
        else:
            entry_allowed.append((brd & allow_border_entry) | allow_interior_entry)
        if t_idx == T - 1:
            exit_allowed.append(np.ones(nt, dtype=bool))
        else:
            exit_allowed.append((brd & allow_border_exit) | allow_interior_exit)

    div_allowed = [
        np.full(len(coords_list[t_idx]), bool(allow_divisions), dtype=bool)
        for t_idx in range(max(0, T - 1))
    ]

    # Spatial radius queries via cKDTree.
    trees = [cKDTree(pts) if len(pts) > 0 else None for pts in coords_list]
    move_edges: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    div_edges: list[tuple[np.ndarray, np.ndarray]] = []
    eff_v_gap = float(v_max if v_gap_max is None else v_gap_max)

    def _radius_pairs(t_src: int, t_dst: int, radius: float, dt_val: float) -> tuple[np.ndarray, np.ndarray]:
        n_src = len(coords_list[t_src])
        n_dst = len(coords_list[t_dst])
        if n_src == 0 or n_dst == 0:
            return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float64)
        if np.isinf(radius):
            uu = np.repeat(np.arange(n_src, dtype=np.int32), n_dst)
            vv = np.tile(np.arange(n_dst, dtype=np.int32), n_src)
        else:
            tsrc = trees[t_src]
            tdst = trees[t_dst]
            assert tsrc is not None and tdst is not None
            nbrs = tsrc.query_ball_tree(tdst, r=radius + 1e-12)
            u_l = []
            v_l = []
            for u, vs in enumerate(nbrs):
                if vs:
                    u_l.append(np.full(len(vs), u, dtype=np.int32))
                    v_l.append(np.asarray(vs, dtype=np.int32))
            if not u_l:
                return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float64)
            uu = np.concatenate(u_l)
            vv = np.concatenate(v_l)
        diff = coords_list[t_src][uu] - coords_list[t_dst][vv]
        dist = np.linalg.norm(diff, axis=1)
        uv = np.column_stack((uu, vv)).astype(np.int32)
        return uv, (dist / dt_val).astype(np.float64)

    for t_src in range(T - 1):
        for dt_f in range(1, max_gap + 1):
            t_dst = t_src + dt_f
            if t_dst >= T:
                continue
            dt_phys = float(time_values[t_dst] - time_values[t_src])
            vmax_pair = float(v_max) if dt_f == 1 else eff_v_gap
            rad = vmax_pair * dt_phys if np.isfinite(vmax_pair) else float("inf")
            uv, costs = _radius_pairs(t_src, t_dst, rad, dt_phys)
            if len(uv) > 0:
                move_edges[(t_src, t_dst)] = (uv, costs)

        if allow_divisions:
            dt_phys_1 = float(time_values[t_src + 1] - time_values[t_src])
            if r_div is not None and v_div_max is not None:
                rad_div = max(float(r_div), float(v_div_max) * dt_phys_1)
            elif v_div_max is not None:
                rad_div = float(v_div_max) * dt_phys_1
            elif r_div is not None:
                rad_div = float(r_div)
            else:
                rad_div = float(v_max) * dt_phys_1 if np.isfinite(v_max) else float("inf")
            div_uv, div_costs = _radius_pairs(t_src, t_src + 1, rad_div, dt_phys_1)
            div_edges.append((div_uv, div_costs))
        else:
            div_edges.append((np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float64)))

    graph = OpenTrackingGraph(
        signals=signals_list,
        move_edges=move_edges,
        div_edges=div_edges,
        entry_allowed=entry_allowed,
        entry_is_border=entry_is_border,
        exit_allowed=exit_allowed,
        exit_is_border=exit_is_border,
        div_allowed=div_allowed,
    )
    return graph, indexed_df
