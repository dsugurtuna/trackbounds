"""Exact state-expanded network flow LP/MILP solver for open populations and mitosis."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import highspy
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from trackbounds.automata import EventAutomaton, count_lineage_events


@dataclass
class OpenTrackingGraph:
    """Frame-by-frame biophysical transition graph with open boundaries and mitosis."""

    signals: list[np.ndarray]
    move_edges: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]
    div_edges: list[tuple[np.ndarray, np.ndarray]]
    entry_allowed: list[np.ndarray]
    entry_is_border: list[np.ndarray]
    exit_allowed: list[np.ndarray]
    exit_is_border: list[np.ndarray]
    div_allowed: list[np.ndarray]

    def __post_init__(self) -> None:
        T = len(self.signals)
        self.T = T
        self.signals = [np.asarray(s, dtype=np.int32).ravel() for s in self.signals]
        self.frame_sizes = [len(s) for s in self.signals]

        if len(self.entry_allowed) != T or len(self.entry_is_border) != T:
            raise ValueError("entry_allowed and entry_is_border must have length T")
        if len(self.exit_allowed) != T or len(self.exit_is_border) != T:
            raise ValueError("exit_allowed and exit_is_border must have length T")
        if len(self.div_edges) != max(0, T - 1) or len(self.div_allowed) != max(0, T - 1):
            raise ValueError("div_edges and div_allowed must have length max(0, T - 1)")

        self.entry_allowed = [np.asarray(a, dtype=bool).ravel() for a in self.entry_allowed]
        self.entry_is_border = [np.asarray(a, dtype=bool).ravel() for a in self.entry_is_border]
        self.exit_allowed = [np.asarray(a, dtype=bool).ravel() for a in self.exit_allowed]
        self.exit_is_border = [np.asarray(a, dtype=bool).ravel() for a in self.exit_is_border]
        self.div_allowed = [np.asarray(a, dtype=bool).ravel() for a in self.div_allowed]

        for t in range(T):
            nt = self.frame_sizes[t]
            for name, arr in (
                ("entry_allowed", self.entry_allowed[t]),
                ("entry_is_border", self.entry_is_border[t]),
                ("exit_allowed", self.exit_allowed[t]),
                ("exit_is_border", self.exit_is_border[t]),
            ):
                if len(arr) != nt:
                    raise ValueError(f"{name}[{t}] length {len(arr)} != {nt}")
            if t < T - 1 and len(self.div_allowed[t]) != nt:
                raise ValueError(f"div_allowed[{t}] length {len(self.div_allowed[t])} != {nt}")

        if T > 0:
            # Frame 0 detections always start tracks; frame T-1 detections always finish.
            self.entry_allowed[0] = np.ones(self.frame_sizes[0], dtype=bool)
            self.exit_allowed[T - 1] = np.ones(self.frame_sizes[T - 1], dtype=bool)

        norm_move: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for (t_src, t_dst), (uv_raw, c_raw) in self.move_edges.items():
            if not (0 <= t_src < t_dst < T):
                raise ValueError(f"Invalid move_edges key {(t_src, t_dst)} for T={T}")
            uv, c_arr = _dedup_edges(
                uv_raw, c_raw, self.frame_sizes[t_src], self.frame_sizes[t_dst]
            )
            if len(uv) > 0:
                norm_move[(int(t_src), int(t_dst))] = (uv, c_arr)
        self.move_edges = norm_move

        norm_div: list[tuple[np.ndarray, np.ndarray]] = []
        for t in range(max(0, T - 1)):
            uv_raw, c_raw = self.div_edges[t]
            uv, c_arr = _dedup_edges(
                uv_raw, c_raw, self.frame_sizes[t], self.frame_sizes[t + 1]
            )
            norm_div.append((uv, c_arr))
        self.div_edges = norm_div


def _dedup_edges(
    uv_raw: np.ndarray,
    cost_raw: np.ndarray,
    n_src: int,
    n_dst: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (M, 2) edge array and deduplicate keeping min cost."""
    arr = np.asarray(uv_raw, dtype=np.int32)
    if arr.size == 0 or n_src == 0 or n_dst == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float64)
    arr = arr.reshape(-1, 2)
    c_arr = np.asarray(cost_raw, dtype=np.float64).ravel()
    if len(c_arr) != len(arr):
        raise ValueError(f"Edge/cost length mismatch: {len(arr)} vs {len(c_arr)}")
    if np.any((arr[:, 0] < 0) | (arr[:, 0] >= n_src) | (arr[:, 1] < 0) | (arr[:, 1] >= n_dst)):
        raise ValueError("Edge indices out of frame bounds")
    codes = arr[:, 0].astype(np.int64) * int(n_dst) + arr[:, 1].astype(np.int64)
    uniq_codes, inv = np.unique(codes, return_inverse=True)
    if len(uniq_codes) < len(arr):
        min_costs = np.full(len(uniq_codes), np.inf, dtype=np.float64)
        np.minimum.at(min_costs, inv, c_arr)
        uv_out = np.column_stack(
            (
                (uniq_codes // n_dst).astype(np.int32),
                (uniq_codes % n_dst).astype(np.int32),
            )
        )
        return uv_out, min_costs
    order = np.argsort(codes)
    return arr[order], c_arr[order]


def _infeasible_result(
    t_start: float,
    status: int | None = None,
    n_vars: int = 0,
    n_rows: int = 0,
) -> dict[str, Any]:
    if status is None:
        status = int(highspy.HighsModelStatus.kInfeasible.value)
    return {
        "status": status,
        "success": False,
        "optimal": False,
        "obj": float("nan"),
        "certified_bound": None,
        "raw_dual_bound": float("nan"),
        "runtime_sec": float(time.perf_counter() - t_start),
        "n_vars": int(n_vars),
        "n_rows": int(n_rows),
    }


def _check_budget_trivially_negative(budgets: dict[str, float | None]) -> bool:
    for k, v in budgets.items():
        if v is None:
            continue
        if k == "min_divisions":
            if float(v) > 1e-9:
                return True
        elif float(v) < -1e-9:
            return True
    lo_d = budgets.get("min_divisions")
    hi_d = budgets.get("max_divisions")
    if lo_d is not None and hi_d is not None and float(lo_d) > float(hi_d) + 1e-9:
        return True
    return False


def solve_open_population(
    graph: OpenTrackingGraph,
    automaton: EventAutomaton,
    division_inheritance: str = "inherit",
    sense: str = "min",
    integer: bool = False,
    construct: bool = False,
    time_limit: float = 30.0,
    max_interior_entries: float | None = None,
    max_border_entries: float | None = None,
    max_total_entries: float | None = None,
    max_interior_exits: float | None = None,
    max_border_exits: float | None = None,
    max_total_exits: float | None = None,
    max_gaps: float | None = None,
    max_divisions: float | None = None,
    min_divisions: float | None = None,
    cost_budget: float | None = None,
) -> dict[str, Any]:
    """Solve exact open-population + mitosis flow LP/MILP over finite-state automata."""
    t_start = time.perf_counter()
    if division_inheritance not in ("inherit", "reset"):
        raise ValueError(
            f"division_inheritance must be 'inherit' or 'reset', got {division_inheritance!r}"
        )
    if sense not in ("min", "max"):
        raise ValueError(f"sense must be 'min' or 'max', got {sense!r}")
    if construct and not integer:
        raise ValueError("construct=True requires integer=True")

    T = graph.T
    S = automaton.alphabet_size
    n_states = automaton.n_states
    ev_s = automaton.event_state
    safe_s = n_states
    total_states = n_states + 1
    init_tab = automaton.init_table
    trans_tab = automaton.trans_table

    for t in range(T):
        sig_t = graph.signals[t]
        if len(sig_t) > 0 and (np.any(sig_t < 0) | np.any(sig_t >= S)):
            raise ValueError(f"Signal symbol out of [0, {S}) at frame {t}")

    budgets: dict[str, float | None] = {
        "max_interior_entries": max_interior_entries,
        "max_border_entries": max_border_entries,
        "max_total_entries": max_total_entries,
        "max_interior_exits": max_interior_exits,
        "max_border_exits": max_border_exits,
        "max_total_exits": max_total_exits,
        "max_gaps": max_gaps,
        "max_divisions": max_divisions,
        "min_divisions": min_divisions,
        "cost_budget": cost_budget,
    }

    if T == 0 or sum(graph.frame_sizes) == 0:
        if _check_budget_trivially_negative(budgets):
            return _infeasible_result(t_start)
        out: dict[str, Any] = {
            "status": 0,
            "success": True,
            "optimal": True,
            "obj": 0.0,
            "certified_bound": 0,
            "raw_dual_bound": 0.0,
            "runtime_sec": float(time.perf_counter() - t_start),
            "n_vars": 0,
            "n_rows": 0,
        }
        if construct:
            out["witness_df"] = pd.DataFrame(
                columns=["t", "det_idx", "track_id", "parent_track_id", "signal"]
            )
        return out

    if max_divisions is not None and float(max_divisions) < -1e-9:
        return _infeasible_result(t_start)
    if min_divisions is not None and max_divisions is not None and float(min_divisions) > float(max_divisions) + 1e-9:
        return _infeasible_result(t_start)
    for b_key, b_val in budgets.items():
        if b_val is not None and b_key != "min_divisions" and float(b_val) < -1e-9:
            return _infeasible_result(t_start)

    const_obj = float(np.sum(init_tab[graph.signals[0]] == ev_s))

    if T == 1:
        if _check_budget_trivially_negative(budgets):
            return _infeasible_result(t_start)
        obj_i = int(round(const_obj))
        out = {
            "status": 0,
            "success": True,
            "optimal": True,
            "obj": float(obj_i),
            "certified_bound": obj_i,
            "raw_dual_bound": float(obj_i),
            "runtime_sec": float(time.perf_counter() - t_start),
            "n_vars": 0,
            "n_rows": 0,
        }
        if construct:
            n0 = graph.frame_sizes[0]
            out["witness_df"] = pd.DataFrame(
                {
                    "t": np.zeros(n0, dtype=np.int64),
                    "det_idx": np.arange(n0, dtype=np.int64),
                    "track_id": np.arange(1, n0 + 1, dtype=np.int64),
                    "parent_track_id": np.full(n0, -1, dtype=np.int64),
                    "signal": graph.signals[0].astype(np.int64),
                }
            )
        return out

    # Organize move edges by source frame for fast sweeps.
    moves_from: list[list[tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(T - 1)]
    for (t_src, t_dst), (uv, c_arr) in sorted(graph.move_edges.items()):
        moves_from[t_src].append((t_dst, uv, c_arr))

    # Pass 0: Backward spatial liveness and division >=2-daughter filtering.
    alive_bwd: list[np.ndarray] = [
        np.zeros(graph.frame_sizes[t], dtype=bool) for t in range(T)
    ]
    alive_bwd[T - 1][:] = True
    filtered_div: list[tuple[np.ndarray, np.ndarray]] = [
        (np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float64))
        for _ in range(T - 1)
    ]

    for t in range(T - 2, -1, -1):
        nt = graph.frame_sizes[t]
        if nt == 0:
            continue
        alive_t = graph.exit_allowed[t].copy()
        for t_dst, uv, _ in moves_from[t]:
            ok = alive_bwd[t_dst][uv[:, 1]]
            if np.any(ok):
                alive_t[uv[ok, 0]] = True

        div_uv, div_c = graph.div_edges[t]
        if len(div_uv) > 0 and np.any(graph.div_allowed[t]):
            ok_div = graph.div_allowed[t][div_uv[:, 0]] & alive_bwd[t + 1][div_uv[:, 1]]
            if np.any(ok_div):
                sub_uv = div_uv[ok_div]
                sub_c = div_c[ok_div]
                deg = np.bincount(sub_uv[:, 0], minlength=nt)
                keep_u = deg >= 2
                if np.any(keep_u):
                    alive_t[keep_u] = True
                    e_keep = keep_u[sub_uv[:, 0]]
                    filtered_div[t] = (sub_uv[e_keep], sub_c[e_keep])

        if not np.all(alive_t):
            return _infeasible_result(t_start)
        alive_bwd[t] = alive_t

    # Pass 1: Forward automaton state reachability reach[t] of shape (N_t, n_states).
    reach: list[np.ndarray] = [
        np.zeros((graph.frame_sizes[t], n_states), dtype=bool) for t in range(T)
    ]
    for t in range(T):
        nt = graph.frame_sizes[t]
        if nt > 0:
            q_init = init_tab[graph.signals[t]]
            allow_e = graph.entry_allowed[t]
            if np.any(allow_e):
                u_e = np.flatnonzero(allow_e)
                reach[t][u_e, q_init[u_e]] = True
            if not np.all(np.any(reach[t], axis=1)):
                return _infeasible_result(t_start)

        if t < T - 1 and nt > 0:
            for t_dst, uv, _ in moves_from[t]:
                u_a, v_a = uv[:, 0], uv[:, 1]
                sv = graph.signals[t_dst][v_a]
                for q in range(n_states):
                    m = reach[t][u_a, q]
                    if np.any(m):
                        reach[t_dst][v_a[m], trans_tab[q, sv[m]]] = True
            div_uv, _ = filtered_div[t]
            if len(div_uv) > 0:
                u_d, v_d = div_uv[:, 0], div_uv[:, 1]
                sv_d = graph.signals[t + 1][v_d]
                if division_inheritance == "inherit":
                    for q in range(n_states):
                        m = reach[t][u_d, q]
                        if np.any(m):
                            reach[t + 1][v_d[m], trans_tab[q, sv_d[m]]] = True
                else:
                    # Any reachable mother can seed reset daughters with init_tab[sv_d].
                    reach[t + 1][v_d, init_tab[sv_d]] = True

    # Pass 2: Backward can_event[t] for SAFE-state compression.
    can_event: list[np.ndarray] = [
        np.zeros((graph.frame_sizes[t], n_states), dtype=bool) for t in range(T)
    ]
    for t in range(T - 2, -1, -1):
        nt = graph.frame_sizes[t]
        if nt == 0:
            continue
        for t_dst, uv, _ in moves_from[t]:
            u_a, v_a = uv[:, 0], uv[:, 1]
            sv = graph.signals[t_dst][v_a]
            for q in range(ev_s):
                m = reach[t][u_a, q]
                if np.any(m):
                    qn = trans_tab[q, sv[m]]
                    hits = (qn == ev_s) | can_event[t_dst][v_a[m], qn]
                    if np.any(hits):
                        np.logical_or.at(can_event[t][:, q], u_a[m], hits)
        if division_inheritance == "inherit":
            div_uv, _ = filtered_div[t]
            if len(div_uv) > 0:
                u_d, v_d = div_uv[:, 0], div_uv[:, 1]
                sv_d = graph.signals[t + 1][v_d]
                for q in range(ev_s):
                    m = reach[t][u_d, q]
                    if np.any(m):
                        qn = trans_tab[q, sv_d[m]]
                        hits = (qn == ev_s) | can_event[t + 1][v_d[m], qn]
                        if np.any(hits):
                            np.logical_or.at(can_event[t][:, q], u_d[m], hits)

    # Map raw states -> compressed states (0..ev_s, safe_s).
    state_map: list[np.ndarray] = []
    active: list[np.ndarray] = []
    init_mapped: list[np.ndarray] = []
    for t in range(T):
        nt = graph.frame_sizes[t]
        smap = np.full((nt, n_states), -1, dtype=np.int32)
        act = np.zeros((nt, total_states), dtype=bool)
        if nt > 0:
            for q in range(n_states):
                r_mask = reach[t][:, q]
                if q == ev_s:
                    smap[:, q] = np.where(r_mask, ev_s, -1)
                    act[:, ev_s] |= r_mask
                else:
                    keep = r_mask & can_event[t][:, q]
                    to_safe = r_mask & ~can_event[t][:, q]
                    smap[:, q] = np.where(keep, q, np.where(to_safe, safe_s, -1))
                    act[:, q] |= keep
                    act[:, safe_s] |= to_safe
            q0_raw = init_tab[graph.signals[t]]
            imapped = smap[np.arange(nt), q0_raw]
            if np.any(graph.entry_allowed[t] & (imapped < 0)):
                raise RuntimeError("Unmapped entry initial state encountered")
        else:
            imapped = np.empty(0, dtype=np.int32)
        state_map.append(smap)
        active.append(act)
        init_mapped.append(imapped)

    # Construct LP/MILP variables.
    col_cursor = 0
    c_parts: list[np.ndarray] = []

    # 1. Birth / entry variables b[t, u] for t > 0.
    b_info: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for t in range(1, T):
        u_b = np.flatnonzero(graph.entry_allowed[t]).astype(np.int32)
        if len(u_b) == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_b = np.empty(0, dtype=bool)
            b_info[t] = (empty_i, empty_i, empty_i, empty_b)
            continue
        cols_b = np.arange(col_cursor, col_cursor + len(u_b), dtype=np.int32)
        col_cursor += len(u_b)
        mq_b = init_mapped[t][u_b]
        is_border_b = graph.entry_is_border[t][u_b]
        trig_b = (init_tab[graph.signals[t][u_b]] == ev_s).astype(np.float64)
        c_parts.append(trig_b)
        b_info[t] = (cols_b, u_b, mq_b, is_border_b)

    # 2. Move / gap-close variables m[(t_src, t_dst, u, v), mq] and division s[(t, u, v), mq].
    # Collect inflow refs grouped by destination frame t_dst for fast conservation/coverage.
    in_m_by_dst: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(T)]
    out_m_by_src: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(T)]
    in_s_by_dst: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(T)]
    all_edge_cols: list[np.ndarray] = []
    all_edge_costs: list[np.ndarray] = []
    gap_edge_cols: list[np.ndarray] = []

    # Division mother variables d[t, u, mq] and exit variables x[t, u, mq] for t < T - 1.
    d_info: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    s_info: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    x_info: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for t in range(T - 1):
        nt = graph.frame_sizes[t]
        if nt == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_b = np.empty(0, dtype=bool)
            d_info[t] = (empty_i, empty_i, empty_i)
            s_info[t] = (empty_i, empty_i, empty_i, empty_i, empty_i)
            x_info[t] = (empty_i, empty_i, empty_i, empty_b)
            continue

        # 2a. Move edges from frame t.
        for t_dst, uv, e_cost in moves_from[t]:
            u_a, v_a = uv[:, 0], uv[:, 1]
            sv = graph.signals[t_dst][v_a]
            is_gap = (t_dst - t) >= 2
            for mq in range(total_states):
                mask = active[t][u_a, mq]
                if not np.any(mask):
                    continue
                uu = u_a[mask]
                vv = v_a[mask]
                costs_q = e_cost[mask]
                if mq == safe_s:
                    mqn = np.full(len(uu), safe_s, dtype=np.int32)
                    c_q = np.zeros(len(uu), dtype=np.float64)
                else:
                    raw_qn = trans_tab[mq, sv[mask]]
                    mqn = state_map[t_dst][vv, raw_qn]
                    if np.any(mqn < 0):
                        raise RuntimeError("Unmapped move target state")
                    c_q = (
                        ((mq != ev_s) & (raw_qn == ev_s)).astype(np.float64)
                        if mq != ev_s
                        else np.zeros(len(uu), dtype=np.float64)
                    )
                cols_m = np.arange(col_cursor, col_cursor + len(uu), dtype=np.int32)
                col_cursor += len(uu)
                c_parts.append(c_q)
                qq = np.full(len(uu), mq, dtype=np.int32)
                out_m_by_src[t].append((cols_m, uu, qq))
                in_m_by_dst[t_dst].append((cols_m, vv, mqn))
                all_edge_cols.append(cols_m)
                all_edge_costs.append(costs_q)
                if is_gap:
                    gap_edge_cols.append(cols_m)

        # 2b. Exit variables x[t, u, mq].
        exit_allow_t = graph.exit_allowed[t]
        if np.any(exit_allow_t):
            x_u, x_mq = np.nonzero(active[t] & exit_allow_t[:, None])
            x_u = x_u.astype(np.int32)
            x_mq = x_mq.astype(np.int32)
            cols_x = np.arange(col_cursor, col_cursor + len(x_u), dtype=np.int32)
            col_cursor += len(x_u)
            c_parts.append(np.zeros(len(x_u), dtype=np.float64))
            x_info[t] = (cols_x, x_u, x_mq, graph.exit_is_border[t][x_u])
        else:
            empty_i = np.empty(0, dtype=np.int32)
            empty_b = np.empty(0, dtype=bool)
            x_info[t] = (empty_i, empty_i, empty_i, empty_b)

        # 2c. Division mother variables d[t, u, mq] and daughter edges s[(t, u, v), mq].
        div_uv, div_cost = filtered_div[t]
        if len(div_uv) > 0:
            can_div_u = np.zeros(nt, dtype=bool)
            can_div_u[div_uv[:, 0]] = True
            d_u, d_mq = np.nonzero(active[t] & can_div_u[:, None])
            d_u = d_u.astype(np.int32)
            d_mq = d_mq.astype(np.int32)
            cols_d = np.arange(col_cursor, col_cursor + len(d_u), dtype=np.int32)
            col_cursor += len(d_u)
            c_parts.append(np.zeros(len(d_u), dtype=np.float64))
            d_info[t] = (cols_d, d_u, d_mq)

            d_col_map = np.full((nt, total_states), -1, dtype=np.int32)
            d_col_map[d_u, d_mq] = cols_d

            u_d, v_d = div_uv[:, 0], div_uv[:, 1]
            sv_d = graph.signals[t + 1][v_d]
            s_cols_l, s_u_l, s_v_l, s_mq_l, s_dcol_l = [], [], [], [], []
            for mq in range(total_states):
                mask = active[t][u_d, mq]
                if not np.any(mask):
                    continue
                uu = u_d[mask]
                vv = v_d[mask]
                costs_q = div_cost[mask]
                if division_inheritance == "inherit":
                    if mq == safe_s:
                        mqn = np.full(len(uu), safe_s, dtype=np.int32)
                        c_q = np.zeros(len(uu), dtype=np.float64)
                    else:
                        raw_qn = trans_tab[mq, sv_d[mask]]
                        mqn = state_map[t + 1][vv, raw_qn]
                        if np.any(mqn < 0):
                            raise RuntimeError("Unmapped inherited division state")
                        c_q = (
                            ((mq != ev_s) & (raw_qn == ev_s)).astype(np.float64)
                            if mq != ev_s
                            else np.zeros(len(uu), dtype=np.float64)
                        )
                else:
                    raw_qn = init_tab[sv_d[mask]]
                    mqn = state_map[t + 1][vv, raw_qn]
                    if np.any(mqn < 0):
                        raise RuntimeError("Unmapped reset division state")
                    c_q = (raw_qn == ev_s).astype(np.float64)

                cols_s = np.arange(col_cursor, col_cursor + len(uu), dtype=np.int32)
                col_cursor += len(uu)
                c_parts.append(c_q)
                qq = np.full(len(uu), mq, dtype=np.int32)
                d_cols_match = d_col_map[uu, mq]
                if np.any(d_cols_match < 0):
                    raise RuntimeError("Missing division mother column mapping")
                s_cols_l.append(cols_s)
                s_u_l.append(uu)
                s_v_l.append(vv)
                s_mq_l.append(qq)
                s_dcol_l.append(d_cols_match)
                in_s_by_dst[t + 1].append((cols_s, vv, mqn))
                all_edge_cols.append(cols_s)
                all_edge_costs.append(costs_q)

            if s_cols_l:
                s_info[t] = (
                    np.concatenate(s_cols_l),
                    np.concatenate(s_u_l),
                    np.concatenate(s_v_l),
                    np.concatenate(s_mq_l),
                    np.concatenate(s_dcol_l),
                )
            else:
                empty_i = np.empty(0, dtype=np.int32)
                s_info[t] = (empty_i, empty_i, empty_i, empty_i, empty_i)
        else:
            empty_i = np.empty(0, dtype=np.int32)
            d_info[t] = (empty_i, empty_i, empty_i)
            s_info[t] = (empty_i, empty_i, empty_i, empty_i, empty_i)

    n_flow_vars = col_cursor
    if n_flow_vars == 0:
        if _check_budget_trivially_negative(budgets):
            return _infeasible_result(t_start)
        obj_i = int(round(const_obj))
        out = {
            "status": 0,
            "success": True,
            "optimal": True,
            "obj": float(obj_i),
            "certified_bound": obj_i,
            "raw_dual_bound": float(obj_i),
            "runtime_sec": float(time.perf_counter() - t_start),
            "n_vars": 0,
            "n_rows": 0,
        }
        return out

    aux_lo_list: list[np.ndarray] = []
    aux_hi_list: list[np.ndarray] = []
    aux_cost_list: list[np.ndarray] = []

    c_vec = np.concatenate(c_parts)
    if sense == "max":
        c_solve_flow = -c_vec
    else:
        c_solve_flow = c_vec

    # Assemble constraints.
    row_blocks: list[np.ndarray] = []
    col_blocks: list[np.ndarray] = []
    val_blocks: list[np.ndarray] = []
    rhs_lo_list: list[np.ndarray] = []
    rhs_hi_list: list[np.ndarray] = []
    row_cursor = 0

    # 1. t = 0 initial outflow: x + sum(out m) + d == 1 for each u in 0..N_0-1.
    n0 = graph.frame_sizes[0]
    if n0 > 0:
        for cols_m, u_m, _ in out_m_by_src[0]:
            row_blocks.append(row_cursor + u_m)
            col_blocks.append(cols_m)
            val_blocks.append(np.ones(len(cols_m), dtype=np.float64))
        cols_x0, u_x0, _, _ = x_info[0]
        if len(cols_x0) > 0:
            row_blocks.append(row_cursor + u_x0)
            col_blocks.append(cols_x0)
            val_blocks.append(np.ones(len(cols_x0), dtype=np.float64))
        cols_d0, u_d0, _ = d_info[0]
        if len(cols_d0) > 0:
            row_blocks.append(row_cursor + u_d0)
            col_blocks.append(cols_d0)
            val_blocks.append(np.ones(len(cols_d0), dtype=np.float64))
        ones_0 = np.ones(n0, dtype=np.float64)
        rhs_lo_list.append(ones_0)
        rhs_hi_list.append(ones_0)
        row_cursor += n0

    # 2. Detection coverage at t = 1..T-1: b[t, u] + sum(in m) + sum(in s) == 1.
    for t in range(1, T):
        nt = graph.frame_sizes[t]
        if nt == 0:
            continue
        cols_b, u_b, _, _ = b_info[t]
        if len(cols_b) > 0:
            row_blocks.append(row_cursor + u_b)
            col_blocks.append(cols_b)
            val_blocks.append(np.ones(len(cols_b), dtype=np.float64))
        for cols_m, v_m, _ in in_m_by_dst[t]:
            row_blocks.append(row_cursor + v_m)
            col_blocks.append(cols_m)
            val_blocks.append(np.ones(len(cols_m), dtype=np.float64))
        for cols_s, v_s, _ in in_s_by_dst[t]:
            row_blocks.append(row_cursor + v_s)
            col_blocks.append(cols_s)
            val_blocks.append(np.ones(len(cols_s), dtype=np.float64))
        ones_t = np.ones(nt, dtype=np.float64)
        rhs_lo_list.append(ones_t)
        rhs_hi_list.append(ones_t)
        row_cursor += nt

    # 3. State conservation at t = 1..T-2 for active (t, u, mq).
    for t in range(1, T - 1):
        nt = graph.frame_sizes[t]
        if nt == 0:
            continue
        rmap = np.full((nt, total_states), -1, dtype=np.int32)
        a_mask = active[t]
        n_r = int(a_mask.sum())
        if n_r == 0:
            continue
        rmap[a_mask] = np.arange(row_cursor, row_cursor + n_r, dtype=np.int32)

        cols_b, u_b, mq_b, _ = b_info[t]
        if len(cols_b) > 0:
            rb = rmap[u_b, mq_b]
            if np.any(rb < 0):
                raise RuntimeError("Invalid birth state row mapping")
            row_blocks.append(rb)
            col_blocks.append(cols_b)
            val_blocks.append(np.ones(len(cols_b), dtype=np.float64))

        for cols_m, v_m, mqn_m in in_m_by_dst[t]:
            rm = rmap[v_m, mqn_m]
            if np.any(rm < 0):
                raise RuntimeError("Invalid incoming move row mapping")
            row_blocks.append(rm)
            col_blocks.append(cols_m)
            val_blocks.append(np.ones(len(cols_m), dtype=np.float64))

        for cols_s, v_s, mqn_s in in_s_by_dst[t]:
            rs = rmap[v_s, mqn_s]
            if np.any(rs < 0):
                raise RuntimeError("Invalid incoming division row mapping")
            row_blocks.append(rs)
            col_blocks.append(cols_s)
            val_blocks.append(np.ones(len(cols_s), dtype=np.float64))

        for cols_m, u_m, mq_m in out_m_by_src[t]:
            rm = rmap[u_m, mq_m]
            if np.any(rm < 0):
                raise RuntimeError("Invalid outgoing move row mapping")
            row_blocks.append(rm)
            col_blocks.append(cols_m)
            val_blocks.append(-np.ones(len(cols_m), dtype=np.float64))

        cols_x, u_x, mq_x, _ = x_info[t]
        if len(cols_x) > 0:
            rx = rmap[u_x, mq_x]
            if np.any(rx < 0):
                raise RuntimeError("Invalid exit row mapping")
            row_blocks.append(rx)
            col_blocks.append(cols_x)
            val_blocks.append(-np.ones(len(cols_x), dtype=np.float64))

        cols_d, u_d, mq_d = d_info[t]
        if len(cols_d) > 0:
            rd = rmap[u_d, mq_d]
            if np.any(rd < 0):
                raise RuntimeError("Invalid division mother row mapping")
            row_blocks.append(rd)
            col_blocks.append(cols_d)
            val_blocks.append(-np.ones(len(cols_d), dtype=np.float64))

        zeros_r = np.zeros(n_r, dtype=np.float64)
        rhs_lo_list.append(zeros_r)
        rhs_hi_list.append(zeros_r)
        row_cursor += n_r

    # 4. Division daughter count and distinct-daughter cap at t = 0..T-2.
    for t in range(T - 1):
        cols_d, u_d, mq_d = d_info[t]
        if len(cols_d) == 0:
            continue
        cols_s, u_s, _, mq_s, d_cols_match = s_info[t]

        # 4a. sum_v s[(t, u, v), mq] - 2 d[t, u, mq] == 0
        nt = graph.frame_sizes[t]
        d_rmap = np.full((nt, total_states), -1, dtype=np.int32)
        d_rmap[u_d, mq_d] = np.arange(row_cursor, row_cursor + len(cols_d), dtype=np.int32)
        row_blocks.append(d_rmap[u_d, mq_d])
        col_blocks.append(cols_d)
        val_blocks.append(np.full(len(cols_d), -2.0, dtype=np.float64))
        row_blocks.append(d_rmap[u_s, mq_s])
        col_blocks.append(cols_s)
        val_blocks.append(np.ones(len(cols_s), dtype=np.float64))
        zeros_d = np.zeros(len(cols_d), dtype=np.float64)
        rhs_lo_list.append(zeros_d)
        rhs_hi_list.append(zeros_d)
        row_cursor += len(cols_d)

        # 4b. s[(t, u, v), mq] - d[t, u, mq] <= 0
        s_rows = np.arange(row_cursor, row_cursor + len(cols_s), dtype=np.int32)
        row_blocks.append(s_rows)
        col_blocks.append(cols_s)
        val_blocks.append(np.ones(len(cols_s), dtype=np.float64))
        row_blocks.append(s_rows)
        col_blocks.append(d_cols_match)
        val_blocks.append(-np.ones(len(cols_s), dtype=np.float64))
        rhs_lo_list.append(np.full(len(cols_s), -1e30, dtype=np.float64))
        rhs_hi_list.append(np.zeros(len(cols_s), dtype=np.float64))
        row_cursor += len(cols_s)

    # 5. Optional linear budgets encoded as block-banded cumulative chains S_t to avoid Cholesky fill-in.
    # For each budget active across frames t=0..T-1: S_0 = sum_{t=0} w x; S_t = S_{t-1} + sum_{t} w x; lo <= S_{T-1} <= hi.
    def _add_banded_budget(
        per_t_cols: list[np.ndarray],
        per_t_weights: list[np.ndarray] | None,
        lo: float,
        hi: float,
    ) -> None:
        nonlocal col_cursor, row_cursor
        active_ts = [t for t in range(T) if len(per_t_cols[t]) > 0]
        if not active_ts:
            if 0.0 < lo - 1e-9 or 0.0 > hi + 1e-9:
                rhs_lo_list.append(np.array([1.0], dtype=np.float64))
                rhs_hi_list.append(np.array([0.0], dtype=np.float64))
                row_cursor += 1
            return

        if len(active_ts) == 1:
            t0 = active_ts[0]
            cols_t = per_t_cols[t0]
            vals_t = (
                np.ones(len(cols_t), dtype=np.float64)
                if per_t_weights is None
                else per_t_weights[t0]
            )
            nz = vals_t != 0.0
            if np.any(nz):
                row_blocks.append(np.full(int(nz.sum()), row_cursor, dtype=np.int32))
                col_blocks.append(cols_t[nz])
                val_blocks.append(vals_t[nz])
            rhs_lo_list.append(np.array([lo], dtype=np.float64))
            rhs_hi_list.append(np.array([hi], dtype=np.float64))
            row_cursor += 1
            return

        k_chain = len(active_ts)
        s_cols = np.arange(col_cursor, col_cursor + k_chain, dtype=np.int32)
        col_cursor += k_chain

        # Bounds on intermediate prefix sums S_k (keep tight when all weights are non-negative).
        all_nonneg = per_t_weights is None or all(
            np.all(per_t_weights[t] >= -1e-12) for t in active_ts
        )
        s_lo = np.zeros(k_chain, dtype=np.float64) if all_nonneg else np.full(k_chain, -1e30, dtype=np.float64)
        s_hi = (
            np.full(k_chain, float(hi) if hi < 1e20 else 1e30, dtype=np.float64)
            if all_nonneg
            else np.full(k_chain, 1e30, dtype=np.float64)
        )
        s_lo[-1] = max(s_lo[-1], float(lo))
        if hi < 1e20:
            s_hi[-1] = min(s_hi[-1], float(hi))
        aux_lo_list.append(s_lo)
        aux_hi_list.append(s_hi)
        aux_cost_list.append(np.zeros(k_chain, dtype=np.float64))

        chain_rows = np.arange(row_cursor, row_cursor + k_chain, dtype=np.int32)
        row_blocks.append(chain_rows)
        col_blocks.append(s_cols)
        val_blocks.append(np.full(k_chain, -1.0, dtype=np.float64))

        row_blocks.append(chain_rows[1:])
        col_blocks.append(s_cols[:-1])
        val_blocks.append(np.ones(k_chain - 1, dtype=np.float64))

        for k_idx, t_val in enumerate(active_ts):
            cols_t = per_t_cols[t_val]
            vals_t = (
                np.ones(len(cols_t), dtype=np.float64)
                if per_t_weights is None
                else per_t_weights[t_val]
            )
            nz = vals_t != 0.0
            if np.any(nz):
                row_blocks.append(np.full(int(nz.sum()), row_cursor + k_idx, dtype=np.int32))
                col_blocks.append(cols_t[nz])
                val_blocks.append(vals_t[nz])

        zeros_k = np.zeros(k_chain, dtype=np.float64)
        rhs_lo_list.append(zeros_k)
        rhs_hi_list.append(zeros_k)
        row_cursor += k_chain

    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float64)

    if max_interior_entries is not None:
        _add_banded_budget(
            [
                b_info[t][0][~b_info[t][3]] if (t >= 1 and len(b_info[t][0]) > 0) else empty_i
                for t in range(T)
            ],
            None,
            -1e30,
            float(max_interior_entries),
        )
    if max_border_entries is not None:
        _add_banded_budget(
            [
                b_info[t][0][b_info[t][3]] if (t >= 1 and len(b_info[t][0]) > 0) else empty_i
                for t in range(T)
            ],
            None,
            -1e30,
            float(max_border_entries),
        )
    if max_total_entries is not None:
        _add_banded_budget(
            [
                b_info[t][0] if (t >= 1 and len(b_info[t][0]) > 0) else empty_i
                for t in range(T)
            ],
            None,
            -1e30,
            float(max_total_entries),
        )
    if max_interior_exits is not None:
        _add_banded_budget(
            [
                x_info[t][0][~x_info[t][3]] if (t < T - 1 and len(x_info[t][0]) > 0) else empty_i
                for t in range(T)
            ],
            None,
            -1e30,
            float(max_interior_exits),
        )
    if max_border_exits is not None:
        _add_banded_budget(
            [
                x_info[t][0][x_info[t][3]] if (t < T - 1 and len(x_info[t][0]) > 0) else empty_i
                for t in range(T)
            ],
            None,
            -1e30,
            float(max_border_exits),
        )
    if max_total_exits is not None:
        _add_banded_budget(
            [
                x_info[t][0] if (t < T - 1 and len(x_info[t][0]) > 0) else empty_i
                for t in range(T)
            ],
            None,
            -1e30,
            float(max_total_exits),
        )
    if max_gaps is not None:
        gap_per_t = [empty_i for _ in range(T)]
        if gap_edge_cols:
            # Group gap edges by source frame via out_m_by_src / moves_from match:
            col_to_t = np.full(n_flow_vars, -1, dtype=np.int32)
            for t in range(T - 1):
                for cm, _, _ in out_m_by_src[t]:
                    col_to_t[cm] = t
            all_g = np.concatenate(gap_edge_cols)
            ts_g = col_to_t[all_g]
            for t_val in range(T - 1):
                m_t = ts_g == t_val
                if np.any(m_t):
                    gap_per_t[t_val] = all_g[m_t]
        _add_banded_budget(gap_per_t, None, -1e30, float(max_gaps))
    if min_divisions is not None or max_divisions is not None:
        lo_d = float(min_divisions) if min_divisions is not None else -1e30
        hi_d = float(max_divisions) if max_divisions is not None else 1e30
        _add_banded_budget(
            [
                d_info[t][0] if (t < T - 1 and len(d_info[t][0]) > 0) else empty_i
                for t in range(T)
            ],
            None,
            lo_d,
            hi_d,
        )
    if cost_budget is not None:
        cost_cols_t = [empty_i for _ in range(T)]
        cost_vals_t = [empty_f for _ in range(T)]
        if all_edge_cols:
            col_to_t = np.full(n_flow_vars, -1, dtype=np.int32)
            for t in range(T - 1):
                for cm, _, _ in out_m_by_src[t]:
                    col_to_t[cm] = t
                cs = s_info[t][0]
                if len(cs) > 0:
                    col_to_t[cs] = t
            all_c = np.concatenate(all_edge_cols)
            all_w = np.concatenate(all_edge_costs)
            ts_c = col_to_t[all_c]
            for t_val in range(T - 1):
                m_t = ts_c == t_val
                if np.any(m_t):
                    cost_cols_t[t_val] = all_c[m_t]
                    cost_vals_t[t_val] = all_w[m_t]
        _add_banded_budget(cost_cols_t, cost_vals_t, -1e30, float(cost_budget))

    n_vars = col_cursor
    n_aux = n_vars - n_flow_vars
    if n_aux > 0:
        c_solve = np.concatenate([c_solve_flow] + aux_cost_list)
        col_lo = np.concatenate([np.zeros(n_flow_vars, dtype=np.float64)] + aux_lo_list)
        col_hi = np.concatenate([np.ones(n_flow_vars, dtype=np.float64)] + aux_hi_list)
    else:
        c_solve = c_solve_flow
        col_lo = np.zeros(n_flow_vars, dtype=np.float64)
        col_hi = np.ones(n_flow_vars, dtype=np.float64)

    if row_blocks:
        A = coo_matrix(
            (
                np.concatenate(val_blocks),
                (np.concatenate(row_blocks), np.concatenate(col_blocks)),
            ),
            shape=(row_cursor, n_vars),
        ).tocsc()
        A.sum_duplicates()
        A.sort_indices()
    else:
        A = coo_matrix(([], ([], [])), shape=(row_cursor, n_vars)).tocsc()

    rhs_lo = np.concatenate(rhs_lo_list) if rhs_lo_list else np.empty(0, dtype=np.float64)
    rhs_hi = np.concatenate(rhs_hi_list) if rhs_hi_list else np.empty(0, dtype=np.float64)

    lp = highspy.HighsLp()
    lp.num_col_ = int(n_vars)
    lp.num_row_ = int(row_cursor)
    lp.col_cost_ = c_solve
    lp.col_lower_ = col_lo
    lp.col_upper_ = col_hi
    lp.row_lower_ = rhs_lo
    lp.row_upper_ = rhs_hi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(np.float64)
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * n_flow_vars + [
            highspy.HighsVarType.kContinuous
        ] * n_aux

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.passModel(lp)
    if integer:
        h.setOptionValue("mip_rel_gap", 0.0)
    else:
        h.setOptionValue("solver", "ipm")
        h.setOptionValue("run_crossover", "off")
        h.setOptionValue("ipm_optimality_tolerance", 1e-7)

    h.run()
    mstatus = h.getModelStatus()
    info = h.getInfo()
    is_optimal = mstatus == highspy.HighsModelStatus.kOptimal
    has_primal = info.primal_solution_status == int(highspy.SolutionStatus.kSolutionStatusFeasible)

    if (
        not integer
        and mstatus not in (
            highspy.HighsModelStatus.kInfeasible,
            highspy.HighsModelStatus.kTimeLimit,
        )
        and (not is_optimal or float(info.max_primal_infeasibility) > 1e-5)
    ):
        h2 = highspy.Highs()
        h2.setOptionValue("output_flag", False)
        h2.setOptionValue("time_limit", float(time_limit))
        h2.passModel(lp)
        h2.run()
        m2 = h2.getModelStatus()
        i2 = h2.getInfo()
        if m2 == highspy.HighsModelStatus.kOptimal and float(i2.max_primal_infeasibility) <= 1e-5:
            h, mstatus, info = h2, m2, i2
            is_optimal = True
            has_primal = True
        elif m2 == highspy.HighsModelStatus.kInfeasible:
            h, mstatus, info = h2, m2, i2
            is_optimal = False
            has_primal = False

    if mstatus == highspy.HighsModelStatus.kInfeasible:
        return _infeasible_result(
            t_start, status=int(mstatus.value), n_vars=n_vars, n_rows=row_cursor
        )

    sign = 1.0 if sense == "min" else -1.0
    if integer:
        raw_obj = (
            float(info.objective_function_value)
            if (is_optimal or has_primal)
            else float("nan")
        )
        obj_val = const_obj + sign * raw_obj if np.isfinite(raw_obj) else float("nan")
        if (is_optimal or has_primal) and np.isfinite(obj_val):
            obj_val = float(int(round(obj_val)))
        raw_dual = float(info.mip_dual_bound)
        if np.isfinite(raw_dual):
            dual_val = const_obj + sign * raw_dual
        elif is_optimal:
            dual_val = obj_val
        else:
            dual_val = float("nan")
        if is_optimal:
            certified = int(round(obj_val))
        elif np.isfinite(dual_val):
            certified = (
                int(max(0, np.ceil(dual_val - 1e-6)))
                if sense == "min"
                else int(max(0, np.floor(dual_val + 1e-6)))
            )
        else:
            certified = None
        success = bool(is_optimal)
        status_code = 0 if is_optimal else int(mstatus.value)
    else:
        if is_optimal and float(info.max_primal_infeasibility) <= 1e-5:
            obj_val = const_obj + sign * float(info.objective_function_value)
            dual_val = obj_val
            certified = (
                int(max(0, np.ceil(dual_val - 1e-6)))
                if sense == "min"
                else int(max(0, np.floor(dual_val + 1e-6)))
            )
            success = True
            status_code = 0
        else:
            obj_val = float("nan")
            dual_val = float("nan")
            certified = None
            success = False
            status_code = int(mstatus.value)

    result: dict[str, Any] = {
        "status": status_code,
        "success": success,
        "optimal": bool(is_optimal),
        "obj": obj_val,
        "certified_bound": certified,
        "raw_dual_bound": dual_val,
        "runtime_sec": float(time.perf_counter() - t_start),
        "n_vars": int(n_vars),
        "n_rows": int(row_cursor),
    }

    if construct and integer and (is_optimal or has_primal):
        x_sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
        witness_df = _extract_open_witness(
            graph=graph,
            x_sol=x_sol,
            b_info=b_info,
            moves_from=moves_from,
            out_m_by_src=out_m_by_src,
            in_m_by_dst=in_m_by_dst,
            s_info=s_info,
        )
        result["witness_df"] = witness_df

    return result


def _extract_open_witness(
    graph: OpenTrackingGraph,
    x_sol: np.ndarray,
    b_info: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    moves_from: list[list[tuple[int, np.ndarray, np.ndarray]]],
    out_m_by_src: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    in_m_by_dst: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    s_info: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Reconstruct explicit open-population + mitosis lineage witness from 0/1 flow."""
    T = graph.T
    node_tid = [np.full(graph.frame_sizes[t], -1, dtype=np.int64) for t in range(T)]
    track_parent: dict[int, int] = {}
    next_tid = 1

    # Frame 0 starts.
    for u in range(graph.frame_sizes[0]):
        node_tid[0][u] = next_tid
        track_parent[next_tid] = -1
        next_tid += 1

    # Entries b[t, u] at t > 0.
    for t in range(1, T):
        cols_b, u_b, _, _ = b_info[t]
        if len(cols_b) > 0:
            active_u = u_b[x_sol[cols_b] > 0.5]
            for u in active_u.tolist():
                node_tid[t][u] = next_tid
                track_parent[next_tid] = -1
                next_tid += 1

    # Step forward from t = 0 .. T - 2 along active move edges and division edges.
    # Reconstruct move edges cleanly by iterating moves_from and matching out_m/in_m order.
    # Wait: each move variable was pushed into out_m_by_src[t] and in_m_by_dst[t_dst] in identical
    # order across moves_from[t]! Better: pair (t_dst, cols_m, u_m, v_m) via matching indices.
    move_pairs_by_src: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = [
        [] for _ in range(T - 1)
    ]
    # Note: active blocks in moves_from[t] each appended once to out_m_by_src[t] and once to in_m_by_dst[t_dst].
    # We can iterate in_m_by_dst across all t_dst? Easier: recover u, v directly because out_m_by_src[t]
    # has exact same col slices as corresponding in_m_by_dst[t_dst]. Build col_to_dst dict per t:
    in_lookup: dict[int, tuple[int, np.ndarray]] = {}
    for t_dst in range(1, T):
        for cols_m, v_m, _ in in_m_by_dst[t_dst]:
            if len(cols_m) > 0:
                in_lookup[int(cols_m[0])] = (t_dst, v_m)

    for t in range(T - 1):
        for cols_m, u_m, _ in out_m_by_src[t]:
            if len(cols_m) == 0:
                continue
            t_dst, v_m = in_lookup[int(cols_m[0])]
            move_pairs_by_src[t].append((t_dst, cols_m, u_m, v_m))

    for t in range(T - 1):
        for t_dst, cols_m, u_m, v_m in move_pairs_by_src[t]:
            act = x_sol[cols_m] > 0.5
            for uu, vv in zip(u_m[act].tolist(), v_m[act].tolist()):
                tid = int(node_tid[t][uu])
                if tid < 0:
                    raise ValueError(f"Unassigned source track at (t={t}, u={uu})")
                if node_tid[t_dst][vv] >= 0:
                    raise ValueError(f"Double assignment at (t={t_dst}, v={vv})")
                node_tid[t_dst][vv] = tid

        cols_s, u_s, v_s, _, _ = s_info[t]
        if len(cols_s) > 0:
            act_s = x_sol[cols_s] > 0.5
            for uu, vv in zip(u_s[act_s].tolist(), v_s[act_s].tolist()):
                parent_tid = int(node_tid[t][uu])
                if parent_tid < 0:
                    raise ValueError(f"Unassigned mother track at (t={t}, u={uu})")
                if node_tid[t + 1][vv] >= 0:
                    raise ValueError(f"Double assignment to daughter at (t={t+1}, v={vv})")
                daughter_tid = next_tid
                next_tid += 1
                track_parent[daughter_tid] = parent_tid
                node_tid[t + 1][vv] = daughter_tid

    rows_t, rows_u, rows_tid, rows_pid, rows_sig = [], [], [], [], []
    for t in range(T):
        nt = graph.frame_sizes[t]
        if nt == 0:
            continue
        if np.any(node_tid[t] < 0):
            raise ValueError(f"Uncovered detections remain at frame {t}")
        tids_t = node_tid[t]
        pids_t = np.array([track_parent[int(tid)] for tid in tids_t], dtype=np.int64)
        rows_t.append(np.full(nt, t, dtype=np.int64))
        rows_u.append(np.arange(nt, dtype=np.int64))
        rows_tid.append(tids_t)
        rows_pid.append(pids_t)
        rows_sig.append(graph.signals[t].astype(np.int64))

    return (
        pd.DataFrame(
            {
                "t": np.concatenate(rows_t),
                "det_idx": np.concatenate(rows_u),
                "track_id": np.concatenate(rows_tid),
                "parent_track_id": np.concatenate(rows_pid),
                "signal": np.concatenate(rows_sig),
            }
        )
        .sort_values(["track_id", "t"], kind="mergesort")
        .reset_index(drop=True)
    )


def solve_open_population_bounds(
    graph: OpenTrackingGraph,
    automaton: EventAutomaton,
    division_inheritance: str = "inherit",
    integer: bool = False,
    construct: bool = False,
    time_limit: float = 30.0,
    **budgets: Any,
) -> dict[str, Any]:
    """Compute certified [lower_bound, upper_bound] interval for an open tracking graph."""
    min_res = solve_open_population(
        graph=graph,
        automaton=automaton,
        division_inheritance=division_inheritance,
        sense="min",
        integer=integer,
        construct=construct,
        time_limit=time_limit,
        **budgets,
    )
    max_res = solve_open_population(
        graph=graph,
        automaton=automaton,
        division_inheritance=division_inheritance,
        sense="max",
        integer=integer,
        construct=construct,
        time_limit=time_limit,
        **budgets,
    )
    return {
        "min_res": min_res,
        "max_res": max_res,
        "lower_bound": min_res["certified_bound"],
        "upper_bound": max_res["certified_bound"],
    }


def verify_open_witness(
    graph: OpenTrackingGraph,
    witness_df: pd.DataFrame,
    automaton: EventAutomaton,
    division_inheritance: str = "inherit",
    expected_events: int | None = None,
    max_interior_entries: float | None = None,
    max_border_entries: float | None = None,
    max_total_entries: float | None = None,
    max_interior_exits: float | None = None,
    max_border_exits: float | None = None,
    max_total_exits: float | None = None,
    max_gaps: float | None = None,
    max_divisions: float | None = None,
    min_divisions: float | None = None,
    cost_budget: float | None = None,
) -> dict[str, Any]:
    """Independently verify coverage, graph feasibility, budgets, and event count of a witness."""
    T = graph.T
    total_dets = sum(graph.frame_sizes)
    if len(witness_df) != total_dets:
        raise AssertionError(
            f"Witness row count {len(witness_df)} != total detections {total_dets}"
        )
    if total_dets == 0:
        if expected_events is not None and expected_events != 0:
            raise AssertionError(f"Expected {expected_events} events on empty graph, got 0")
        return {"events": 0, "n_divisions": 0, "n_gaps": 0}

    # Verify exact 1-to-1 detection coverage and signal matching.
    seen_per_t = [np.zeros(graph.frame_sizes[t], dtype=np.int64) for t in range(T)]
    w_t = witness_df["t"].to_numpy(dtype=np.int64)
    w_u = witness_df["det_idx"].to_numpy(dtype=np.int64)
    w_sig = witness_df["signal"].to_numpy(dtype=np.int32)
    for t_val, u_val, s_val in zip(w_t.tolist(), w_u.tolist(), w_sig.tolist()):
        if not (0 <= t_val < T and 0 <= u_val < graph.frame_sizes[t_val]):
            raise AssertionError(f"Invalid detection (t={t_val}, u={u_val})")
        if s_val != int(graph.signals[t_val][u_val]):
            raise AssertionError(f"Signal mismatch at (t={t_val}, u={u_val})")
        seen_per_t[t_val][u_val] += 1
    for t in range(T):
        if not np.all(seen_per_t[t] == 1):
            raise AssertionError(f"Detections at frame {t} are not covered cleanly once")

    # Build fast lookup dicts for edge costs.
    move_cost_map: dict[tuple[int, int], dict[tuple[int, int], float]] = {}
    for (t_src, t_dst), (uv, c_arr) in graph.move_edges.items():
        move_cost_map[(t_src, t_dst)] = {
            (int(u), int(v)): float(c) for (u, v), c in zip(uv.tolist(), c_arr.tolist())
        }
    div_cost_map: list[dict[tuple[int, int], float]] = []
    for t in range(max(0, T - 1)):
        uv, c_arr = graph.div_edges[t]
        div_cost_map.append(
            {(int(u), int(v)): float(c) for (u, v), c in zip(uv.tolist(), c_arr.tolist())}
        )

    df = witness_df.sort_values(["track_id", "t"], kind="mergesort")
    tracks: dict[int, dict[str, Any]] = {}
    children_map: dict[int, list[int]] = {}
    for tid, grp in df.groupby("track_id", sort=False):
        tid_i = int(tid)
        ts = grp["t"].to_numpy(dtype=np.int64)
        us = grp["det_idx"].to_numpy(dtype=np.int64)
        pids = np.unique(grp["parent_track_id"].to_numpy(dtype=np.int64))
        if len(pids) != 1:
            raise AssertionError(f"Track {tid_i} has inconsistent parent_track_id values")
        pid_i = int(pids[0])
        if np.any(np.diff(ts) <= 0):
            raise AssertionError(f"Track {tid_i} does not have strictly increasing frames")
        tracks[tid_i] = {"t": ts, "u": us, "parent": pid_i}
        if pid_i >= 0:
            children_map.setdefault(pid_i, []).append(tid_i)

    n_int_entries = 0
    n_brd_entries = 0
    n_tot_entries = 0
    n_int_exits = 0
    n_brd_exits = 0
    n_tot_exits = 0
    n_gaps = 0
    n_divisions = 0
    total_cost = 0.0

    for tid_i, info in tracks.items():
        ts, us, pid_i = info["t"], info["u"], info["parent"]
        t_start, u_start = int(ts[0]), int(us[0])
        if pid_i < 0:
            if t_start > 0:
                if not graph.entry_allowed[t_start][u_start]:
                    raise AssertionError(f"Disallowed entry at (t={t_start}, u={u_start})")
                n_tot_entries += 1
                if graph.entry_is_border[t_start][u_start]:
                    n_brd_entries += 1
                else:
                    n_int_entries += 1
        else:
            if pid_i not in tracks:
                raise AssertionError(f"Missing parent track {pid_i} for track {tid_i}")

        for k in range(len(ts) - 1):
            t0, u0 = int(ts[k]), int(us[k])
            t1, u1 = int(ts[k + 1]), int(us[k + 1])
            key = (t0, t1)
            if key not in move_cost_map or (u0, u1) not in move_cost_map[key]:
                raise AssertionError(f"Infeasible move edge {(t0, u0)} -> {(t1, u1)}")
            total_cost += move_cost_map[key][(u0, u1)]
            if t1 - t0 >= 2:
                n_gaps += 1

        t_end, u_end = int(ts[-1]), int(us[-1])
        kids = children_map.get(tid_i, [])
        if len(kids) == 0:
            if t_end < T - 1:
                if not graph.exit_allowed[t_end][u_end]:
                    raise AssertionError(f"Disallowed exit at (t={t_end}, u={u_end})")
                n_tot_exits += 1
                if graph.exit_is_border[t_end][u_end]:
                    n_brd_exits += 1
                else:
                    n_int_exits += 1
        elif len(kids) == 2:
            if t_end >= T - 1 or not graph.div_allowed[t_end][u_end]:
                raise AssertionError(f"Disallowed division at (t={t_end}, u={u_end})")
            u_kids = []
            for kid in kids:
                kinfo = tracks[kid]
                kt0, ku0 = int(kinfo["t"][0]), int(kinfo["u"][0])
                if kt0 != t_end + 1:
                    raise AssertionError(
                        f"Daughter {kid} starts at t={kt0}, expected {t_end + 1}"
                    )
                if (u_end, ku0) not in div_cost_map[t_end]:
                    raise AssertionError(
                        f"Infeasible division edge (t={t_end}, u={u_end}) -> (t={kt0}, v={ku0})"
                    )
                total_cost += div_cost_map[t_end][(u_end, ku0)]
                u_kids.append(ku0)
            if u_kids[0] == u_kids[1]:
                raise AssertionError(f"Division at (t={t_end}, u={u_end}) duplicated daughter")
            n_divisions += 1
        else:
            raise AssertionError(
                f"Track {tid_i} has invalid child count {len(kids)} (expected 0 or 2)"
            )

    def _check_max(val: float, lim: float | None, name: str) -> None:
        if lim is not None and val > float(lim) + 1e-5:
            raise AssertionError(f"{name}={val} exceeds limit {lim}")

    _check_max(n_int_entries, max_interior_entries, "interior_entries")
    _check_max(n_brd_entries, max_border_entries, "border_entries")
    _check_max(n_tot_entries, max_total_entries, "total_entries")
    _check_max(n_int_exits, max_interior_exits, "interior_exits")
    _check_max(n_brd_exits, max_border_exits, "border_exits")
    _check_max(n_tot_exits, max_total_exits, "total_exits")
    _check_max(n_gaps, max_gaps, "gaps")
    _check_max(n_divisions, max_divisions, "divisions")
    if min_divisions is not None and n_divisions < float(min_divisions) - 1e-5:
        raise AssertionError(f"divisions={n_divisions} below min_divisions={min_divisions}")
    _check_max(total_cost, cost_budget, "total_cost")

    counts = count_lineage_events(
        witness_df, automaton=automaton, division_inheritance=division_inheritance
    )
    if expected_events is not None and counts["events"] != expected_events:
        raise AssertionError(
            f"Expected {expected_events} events, got {counts['events']}"
        )

    return {
        "events": counts["events"],
        "n_interior_entries": n_int_entries,
        "n_border_entries": n_brd_entries,
        "n_total_entries": n_tot_entries,
        "n_interior_exits": n_int_exits,
        "n_border_exits": n_brd_exits,
        "n_total_exits": n_tot_exits,
        "n_gaps": n_gaps,
        "n_divisions": n_divisions,
        "total_cost": total_cost,
    }
