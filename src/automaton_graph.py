"""Exact state-expanded network flow LP/MILP solver with state pruning and HiGHS."""

from __future__ import annotations

import re
import time
from typing import Any, Sequence

import highspy
import numpy as np
from scipy.sparse import coo_matrix


def count_returns_matrix(sig_matrix: np.ndarray, gap: int = 3) -> int:
    """Count rows in a binary matrix that contain the pattern ``1 0{gap,} 1``."""
    arr = np.asarray(sig_matrix, dtype=np.int8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    if gap < 1:
        raise ValueError(f"gap must be >= 1, got {gap}")

    pattern = re.compile(rf"1.*0{{{gap},}}.*1")
    count = 0
    for row in arr:
        if pattern.search("".join(map(str, row.tolist()))):
            count += 1
    return count


def _transition(q: int, s_next: int, gap: int) -> int:
    """Automaton transition function tau(q, s_next) for 1 0{gap,} 1 detection."""
    ret = gap + 2
    if q == ret:
        return ret
    if q == 0:
        return 1 if s_next == 1 else 0
    if 1 <= q <= gap:
        return 1 if s_next == 1 else q + 1
    return ret if s_next == 1 else gap + 1


def verify_witness(
    signals: np.ndarray,
    edges_per_step: Sequence[np.ndarray | Sequence[tuple[int, int]]],
    paths_idx: np.ndarray,
    gap: int,
    expected_returns: int,
    edge_costs: Sequence[np.ndarray] | None = None,
    cost_budget: float | None = None,
) -> None:
    """Independently verify that constructed trajectories form a valid exact witness."""
    sig = np.asarray(signals, dtype=np.int8)
    T, N = sig.shape
    paths = np.asarray(paths_idx, dtype=np.int64)
    if paths.shape != (N, T):
        raise AssertionError(f"Expected paths_idx shape {(N, T)}, got {paths.shape}")
    if len(edges_per_step) != max(0, T - 1):
        raise AssertionError(
            f"Expected {max(0, T - 1)} edge steps, got {len(edges_per_step)}"
        )
    if edge_costs is not None and len(edge_costs) != max(0, T - 1):
        raise AssertionError(
            f"Expected {max(0, T - 1)} cost arrays, got {len(edge_costs)}"
        )

    expected_perm = np.arange(N, dtype=np.int64)
    for t in range(T):
        if not np.array_equal(np.sort(paths[:, t]), expected_perm):
            raise AssertionError(f"Frame {t} does not form a bijection over 0..{N - 1}")

    total_used_cost = 0.0
    for t in range(T - 1):
        edges_arr = np.asarray(edges_per_step[t], dtype=np.int64).reshape(-1, 2)
        if len(edges_arr) == 0:
            raise AssertionError(f"No feasible edges at step {t}")
        edge_codes = edges_arr[:, 0] * N + edges_arr[:, 1]
        if edge_costs is not None:
            costs_arr = np.asarray(edge_costs[t], dtype=np.float64).ravel()
            if len(costs_arr) != len(edges_arr):
                raise AssertionError(f"Edge/cost length mismatch at step {t}")
            uniq_codes, inv = np.unique(edge_codes, return_inverse=True)
            if len(uniq_codes) < len(edge_codes):
                min_costs = np.full(len(uniq_codes), np.inf, dtype=np.float64)
                np.minimum.at(min_costs, inv, costs_arr)
                edge_codes_sorted = uniq_codes
                costs_sorted = min_costs
            else:
                order = np.argsort(edge_codes)
                edge_codes_sorted = edge_codes[order]
                costs_sorted = costs_arr[order]
        else:
            edge_codes_sorted = np.sort(edge_codes)
            costs_sorted = None

        used_codes = paths[:, t] * N + paths[:, t + 1]
        pos = np.searchsorted(edge_codes_sorted, used_codes)
        valid = (pos < len(edge_codes_sorted)) & (
            edge_codes_sorted[np.minimum(pos, len(edge_codes_sorted) - 1)] == used_codes
        )
        if not np.all(valid):
            raise AssertionError(f"Infeasible edge used at step {t}")
        if costs_sorted is not None:
            total_used_cost += float(np.sum(costs_sorted[pos]))

    if cost_budget is not None:
        if edge_costs is None:
            raise ValueError("cost_budget requires edge_costs in verify_witness")
        if total_used_cost > float(cost_budget) + 1e-5:
            raise AssertionError(
                f"Used edge cost {total_used_cost:.6f} exceeds budget {float(cost_budget):.6f}"
            )

    t_grid = np.arange(T)[None, :]
    paths_sig = sig[t_grid, paths]
    actual_returns = count_returns_matrix(paths_sig, gap=gap)
    if actual_returns != expected_returns:
        raise AssertionError(
            f"Expected {expected_returns} returns, got {actual_returns}"
        )


def _extract_witness_from_flows(
    signals: np.ndarray,
    T: int,
    N: int,
    step_f_info: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    x_sol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose an integer 0/1 edge flow solution into N explicit trajectories."""
    paths_idx = np.zeros((N, T), dtype=np.int64)
    paths_idx[:, 0] = np.arange(N, dtype=np.int64)
    for t in range(T - 1):
        f_col, f_u, f_v, _, _ = step_f_info[t]
        active = x_sol[f_col] > 0.5
        act_u = f_u[active]
        act_v = f_v[active]
        if len(act_u) != N:
            raise ValueError(f"Expected {N} active edges at step {t}, got {len(act_u)}")
        next_map = np.full(N, -1, dtype=np.int64)
        for u, v in zip(act_u, act_v):
            if next_map[u] != -1:
                raise ValueError(f"Multiple active outgoing edges for u={u} at step {t}")
            next_map[u] = v
        if np.any(next_map < 0):
            raise ValueError(f"Missing outgoing edge at step {t}")
        paths_idx[:, t + 1] = next_map[paths_idx[:, t]]

    t_grid = np.arange(T)[None, :]
    paths_sig = signals[t_grid, paths_idx].astype(np.int8)
    return paths_idx, paths_sig


def solve_graph_min_returns(
    signals: np.ndarray,
    edges_per_step: Sequence[np.ndarray | Sequence[tuple[int, int]]],
    gap: int = 3,
    integer: bool = False,
    time_limit: float = 30.0,
    construct: bool = False,
    edge_costs: Sequence[np.ndarray] | None = None,
    cost_budget: float | None = None,
    sense: str = "min",
) -> dict[str, Any]:
    """Solve the min/max-return pruned state-expanded flow LP/MILP via HiGHS."""
    if sense not in ("min", "max"):
        raise ValueError(f"sense must be 'min' or 'max', got {sense!r}")
    t_start = time.perf_counter()
    sig = np.asarray(signals, dtype=np.int8)
    if sig.ndim != 2:
        raise ValueError(f"signals must be 2D (T, N), got {sig.shape}")
    if not np.all((sig == 0) | (sig == 1)):
        raise ValueError("signals must contain only 0 and 1")
    if gap < 1:
        raise ValueError(f"gap must be >= 1, got {gap}")
    if construct and not integer:
        raise ValueError("construct=True requires integer=True")

    T, N = sig.shape
    if len(edges_per_step) != max(0, T - 1):
        raise ValueError(
            f"Expected {max(0, T - 1)} step edge arrays, got {len(edges_per_step)}"
        )
    if edge_costs is not None and len(edge_costs) != max(0, T - 1):
        raise ValueError(
            f"Expected {max(0, T - 1)} step cost arrays, got {len(edge_costs)}"
        )
    if cost_budget is not None and edge_costs is None and T > 1:
        raise ValueError("cost_budget requires edge_costs when T > 1")

    if T == 0 or N == 0:
        return {
            "status": 0,
            "success": True,
            "obj": 0.0,
            "lb": 0.0,
            "ub": 0.0,
            "n_edges_mean": 0.0,
            "runtime_sec": float(time.perf_counter() - t_start),
        }

    if T == 1:
        if cost_budget is not None and float(cost_budget) < -1e-9:
            return {
                "status": int(highspy.HighsModelStatus.kInfeasible.value),
                "success": False,
                "obj": float("nan"),
                "lb": float("nan"),
                "ub": float("nan"),
                "n_edges_mean": 0.0,
                "runtime_sec": float(time.perf_counter() - t_start),
            }
        out: dict[str, Any] = {
            "status": 0,
            "success": True,
            "obj": 0.0,
            "lb": 0.0,
            "ub": 0.0,
            "n_edges_mean": 0.0,
            "runtime_sec": float(time.perf_counter() - t_start),
        }
        if construct:
            out["paths_idx"] = np.arange(N, dtype=np.int64)[:, None]
            out["paths_sig"] = sig.T.copy()
        return out

    ret = gap + 2
    n_states = gap + 3
    safe = n_states
    total_states = n_states + 1

    trans_table = np.zeros((n_states, 2), dtype=np.int32)
    for q in range(n_states):
        trans_table[q, 0] = _transition(q, 0, gap)
        trans_table[q, 1] = _transition(q, 1, gap)

    # Normalize and deduplicate edge arrays (keeping min cost on duplicates) per step.
    norm_edges: list[np.ndarray] = []
    norm_costs: list[np.ndarray] | None = [] if edge_costs is not None else None
    total_edges = 0
    for t in range(T - 1):
        arr = np.asarray(edges_per_step[t], dtype=np.int32)
        if arr.size == 0:
            arr = np.empty((0, 2), dtype=np.int32)
            cost_arr = np.empty(0, dtype=np.float64) if norm_costs is not None else None
        else:
            arr = arr.reshape(-1, 2)
            if np.any((arr < 0) | (arr >= N)):
                raise ValueError(f"Edge indices out of range [0, {N}) at step {t}")
            codes = arr[:, 0].astype(np.int64) * N + arr[:, 1].astype(np.int64)
            if norm_costs is not None:
                cost_arr = np.asarray(edge_costs[t], dtype=np.float64).ravel()
                if len(cost_arr) != len(arr):
                    raise ValueError(
                        f"Expected {len(arr)} edge costs at step {t}, got {len(cost_arr)}"
                    )
                uniq_codes, inv = np.unique(codes, return_inverse=True)
                if len(uniq_codes) < len(arr):
                    min_costs = np.full(len(uniq_codes), np.inf, dtype=np.float64)
                    np.minimum.at(min_costs, inv, cost_arr)
                    arr = np.column_stack(
                        ((uniq_codes // N).astype(np.int32), (uniq_codes % N).astype(np.int32))
                    )
                    cost_arr = min_costs
            else:
                cost_arr = None
                _, uniq_idx = np.unique(codes, return_index=True)
                if len(uniq_idx) < len(arr):
                    arr = arr[np.sort(uniq_idx)]
        norm_edges.append(arr)
        if norm_costs is not None and cost_arr is not None:
            norm_costs.append(cost_arr)
        total_edges += len(arr)

    n_edges_mean = total_edges / ((T - 1) * N)

    # Alive node pruning (forward and backward reachability along edges).
    alive_fwd = np.zeros((T, N), dtype=bool)
    alive_fwd[0] = True
    for t in range(T - 1):
        arr = norm_edges[t]
        if len(arr):
            m = alive_fwd[t, arr[:, 0]]
            if np.any(m):
                alive_fwd[t + 1, arr[m, 1]] = True

    alive_bwd = np.zeros((T, N), dtype=bool)
    alive_bwd[T - 1] = True
    for t in range(T - 2, -1, -1):
        arr = norm_edges[t]
        if len(arr):
            m = alive_bwd[t + 1, arr[:, 1]]
            if np.any(m):
                alive_bwd[t, arr[m, 0]] = True

    alive = alive_fwd & alive_bwd
    if not np.all(alive):
        return {
            "status": int(highspy.HighsModelStatus.kInfeasible.value),
            "success": False,
            "obj": float("nan"),
            "lb": float("nan"),
            "n_edges_mean": float(n_edges_mean),
            "runtime_sec": float(time.perf_counter() - t_start),
        }

    # Filter edges to alive nodes (all nodes are alive here, keep clean).
    # Pass 1: Forward automaton state reachability reach[t, u, q].
    reach = np.zeros((T, N, n_states), dtype=bool)
    for u in range(N):
        reach[0, u, int(sig[0, u])] = True

    for t in range(T - 1):
        arr = norm_edges[t]
        u_a, v_a = arr[:, 0], arr[:, 1]
        sv = sig[t + 1, v_a]
        for q in range(n_states):
            m = reach[t, u_a, q]
            if np.any(m):
                reach[t + 1, v_a[m], trans_table[q, sv[m]]] = True

    # Pass 2: Backward can_ret[t, u, q] for merging unreachable-to-RET states into SAFE.
    can_ret = np.zeros((T, N, n_states), dtype=bool)
    can_ret[T - 1, :, ret] = reach[T - 1, :, ret]
    for t in range(T - 2, -1, -1):
        arr = norm_edges[t]
        u_a, v_a = arr[:, 0], arr[:, 1]
        sv = sig[t + 1, v_a]
        for q in range(n_states):
            m = reach[t, u_a, q]
            if np.any(m):
                qn = trans_table[q, sv[m]]
                hits = can_ret[t + 1, v_a[m], qn]
                if np.any(hits):
                    np.logical_or.at(can_ret[t, :, q], u_a[m], hits)

    # Map reachable states (0..RET) -> active merged states (0..RET, SAFE).
    state_map = np.full((T, N, n_states), -1, dtype=np.int32)
    active = np.zeros((T, N, total_states), dtype=bool)
    for q in range(n_states):
        r_mask = reach[:, :, q]
        if q == ret:
            state_map[:, :, q] = np.where(r_mask, ret, -1)
            active[:, :, ret] |= r_mask
        else:
            keep = r_mask & can_ret[:, :, q]
            to_safe = r_mask & ~can_ret[:, :, q]
            state_map[:, :, q] = np.where(keep, q, np.where(to_safe, safe, -1))
            active[:, :, q] |= keep
            active[:, :, safe] |= to_safe

    # Build edge flow variables f[t, (u, v), mq] without any y node variables.
    f_col_cursor = 0
    step_f_info: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    step_f_costs: list[np.ndarray] = []

    for t in range(T - 1):
        arr = norm_edges[t]
        u_a, v_a = arr[:, 0], arr[:, 1]
        sv = sig[t + 1, v_a]
        cost_t = norm_costs[t] if norm_costs is not None else None

        u_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        mq_parts: list[np.ndarray] = []
        mqn_parts: list[np.ndarray] = []
        cost_parts: list[np.ndarray] = []

        for mq in range(total_states):
            m = active[t, u_a, mq]
            if not np.any(m):
                continue
            uu = u_a[m]
            vv = v_a[m]
            qq = np.full(len(uu), mq, dtype=np.int32)
            if mq == safe:
                qn = np.full(len(uu), safe, dtype=np.int32)
            else:
                raw_qn = trans_table[mq, sv[m]]
                qn = state_map[t + 1, vv, raw_qn]
                if np.any(qn < 0):
                    raise RuntimeError("Unmapped target state encountered during construction")
            u_parts.append(uu)
            v_parts.append(vv)
            mq_parts.append(qq)
            mqn_parts.append(qn)
            if cost_t is not None:
                cost_parts.append(cost_t[m])

        f_u = np.concatenate(u_parts)
        f_v = np.concatenate(v_parts)
        f_mq = np.concatenate(mq_parts)
        f_mqn = np.concatenate(mqn_parts)
        f_col = np.arange(f_col_cursor, f_col_cursor + len(f_u), dtype=np.int32)
        f_col_cursor += len(f_u)
        step_f_info.append((f_col, f_u, f_v, f_mq, f_mqn))
        if cost_t is not None:
            step_f_costs.append(np.concatenate(cost_parts))

    n_vars = f_col_cursor

    # Assemble sparse constraints A f within [rhs_lo, rhs_hi].
    row_blocks: list[np.ndarray] = []
    col_blocks: list[np.ndarray] = []
    val_blocks: list[np.ndarray] = []
    rhs_lo_list: list[np.ndarray] = []
    rhs_hi_list: list[np.ndarray] = []
    row_cursor = 0

    # 1. t = 0 outflow: sum_v f[0, (u, v), q0] = 1 for each u.
    fc0, fu0, _, _, _ = step_f_info[0]
    row_blocks.append(row_cursor + fu0)
    col_blocks.append(fc0)
    val_blocks.append(np.ones(len(fc0), dtype=np.float64))
    ones_n = np.ones(N, dtype=np.float64)
    rhs_lo_list.append(ones_n)
    rhs_hi_list.append(ones_n)
    row_cursor += N

    # 2. Observation coverage at t = 1..T-1: sum_{u, mq} f[t-1, (u, v), mq] = 1 for each v.
    for t in range(1, T):
        fc, _, fv, _, _ = step_f_info[t - 1]
        row_blocks.append(row_cursor + fv)
        col_blocks.append(fc)
        val_blocks.append(np.ones(len(fc), dtype=np.float64))
        rhs_lo_list.append(ones_n)
        rhs_hi_list.append(ones_n)
        row_cursor += N

    # 3. State conservation at t = 1..T-2 for active (t, u, mq).
    for t in range(1, T - 1):
        rmap = np.full((N, total_states), -1, dtype=np.int32)
        a_mask = active[t]
        n_r = int(a_mask.sum())
        rmap[a_mask] = np.arange(row_cursor, row_cursor + n_r, dtype=np.int32)

        fc_in, _, fv_in, _, fmqn_in = step_f_info[t - 1]
        r_in = rmap[fv_in, fmqn_in]
        if np.any(r_in < 0):
            raise RuntimeError("Invalid inflow row mapping")
        row_blocks.append(r_in)
        col_blocks.append(fc_in)
        val_blocks.append(np.ones(len(fc_in), dtype=np.float64))

        fc_out, fu_out, _, fmq_out, _ = step_f_info[t]
        r_out = rmap[fu_out, fmq_out]
        if np.any(r_out < 0):
            raise RuntimeError("Invalid outflow row mapping")
        row_blocks.append(r_out)
        col_blocks.append(fc_out)
        val_blocks.append(-np.ones(len(fc_out), dtype=np.float64))

        zeros_r = np.zeros(n_r, dtype=np.float64)
        rhs_lo_list.append(zeros_r)
        rhs_hi_list.append(zeros_r)
        row_cursor += n_r

    # 4. Optional linear edge cost budget: sum cost * f <= cost_budget.
    if edge_costs is not None and cost_budget is not None:
        all_fc = np.concatenate([x[0] for x in step_f_info])
        all_fcost = np.concatenate(step_f_costs)
        nz = all_fcost != 0.0
        if np.any(nz):
            row_blocks.append(np.full(int(nz.sum()), row_cursor, dtype=np.int32))
            col_blocks.append(all_fc[nz])
            val_blocks.append(all_fcost[nz])
        rhs_lo_list.append(np.array([-1e30], dtype=np.float64))
        rhs_hi_list.append(np.array([float(cost_budget)], dtype=np.float64))
        row_cursor += 1

    A = coo_matrix(
        (
            np.concatenate(val_blocks),
            (np.concatenate(row_blocks), np.concatenate(col_blocks)),
        ),
        shape=(row_cursor, n_vars),
    ).tocsc()
    A.sum_duplicates()
    A.sort_indices()
    rhs_lo = np.concatenate(rhs_lo_list)
    rhs_hi = np.concatenate(rhs_hi_list)

    # Objective: minimize (or maximize via -c) flow entering RET at t = T - 1.
    c = np.zeros(n_vars, dtype=np.float64)
    fc_last, _, _, _, fmqn_last = step_f_info[T - 2]
    c[fc_last[fmqn_last == ret]] = 1.0 if sense == "min" else -1.0

    # Configure and solve with HiGHS.
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))

    lp = highspy.HighsLp()
    lp.num_col_ = int(n_vars)
    lp.num_row_ = int(row_cursor)
    lp.col_cost_ = c
    lp.col_lower_ = np.zeros(n_vars, dtype=np.float64)
    lp.col_upper_ = np.ones(n_vars, dtype=np.float64)
    lp.row_lower_ = rhs_lo
    lp.row_upper_ = rhs_hi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(np.float64)

    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * n_vars
        h.passModel(lp)
        h.setOptionValue("mip_rel_gap", 0.0)
    else:
        h.passModel(lp)
        h.setOptionValue("solver", "ipm")
        h.setOptionValue("run_crossover", "off")
        h.setOptionValue("ipm_optimality_tolerance", 1e-7)

    h.run()
    mstatus = h.getModelStatus()
    info = h.getInfo()
    is_optimal = mstatus == highspy.HighsModelStatus.kOptimal
    has_primal = info.primal_solution_status == int(highspy.SolutionStatus.kSolutionStatusFeasible)

    if not integer and (
        not is_optimal or float(info.max_primal_infeasibility) > 1e-5
    ):
        # Fallback to simplex with crossover if IPM failed or lost precision.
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

    sign = 1.0 if sense == "min" else -1.0

    if integer:
        raw_obj = float(info.objective_function_value) if (is_optimal or has_primal) else float("nan")
        obj_val = sign * raw_obj if np.isfinite(raw_obj) else float("nan")
        if is_optimal and np.isfinite(obj_val):
            obj_val = float(int(round(obj_val)))
        raw_dual = float(info.mip_dual_bound)
        if np.isfinite(raw_dual):
            dual_val = sign * raw_dual
        elif is_optimal:
            dual_val = obj_val
        else:
            dual_val = float("nan")
        if sense == "min":
            lb_val, ub_val = dual_val, obj_val
        else:
            lb_val, ub_val = obj_val, dual_val
        status_code = 0 if is_optimal else int(mstatus.value)
        success = bool(is_optimal)
    else:
        if is_optimal:
            if float(info.max_primal_infeasibility) > 1e-5:
                raise RuntimeError(
                    f"LP optimal status with large primal infeasibility: {info.max_primal_infeasibility}"
                )
            obj_val = sign * float(info.objective_function_value)
            lb_val = obj_val
            ub_val = obj_val
            status_code = 0
            success = True
        else:
            obj_val = float("nan")
            lb_val = float("nan")
            ub_val = float("nan")
            status_code = int(mstatus.value)
            success = False

    result: dict[str, Any] = {
        "status": status_code,
        "success": success,
        "obj": obj_val,
        "lb": lb_val,
        "ub": ub_val,
        "n_edges_mean": float(n_edges_mean),
        "runtime_sec": float(time.perf_counter() - t_start),
    }

    if construct and integer and success:
        x_sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
        paths_idx, paths_sig = _extract_witness_from_flows(
            sig, T, N, step_f_info, x_sol
        )
        result["paths_idx"] = paths_idx
        result["paths_sig"] = paths_sig

    return result


def solve_graph_bounds(
    signals: np.ndarray,
    edges_per_step: Sequence[np.ndarray | Sequence[tuple[int, int]]],
    gap: int = 3,
    integer: bool = False,
    time_limit: float = 30.0,
    construct: bool = False,
    edge_costs: Sequence[np.ndarray] | None = None,
    cost_budget: float | None = None,
) -> dict[str, Any]:
    """Compute certified [lower_bound, upper_bound] interval on closed-population returns."""
    min_res = solve_graph_min_returns(
        signals=signals,
        edges_per_step=edges_per_step,
        gap=gap,
        integer=integer,
        time_limit=time_limit,
        construct=construct,
        edge_costs=edge_costs,
        cost_budget=cost_budget,
        sense="min",
    )
    max_res = solve_graph_min_returns(
        signals=signals,
        edges_per_step=edges_per_step,
        gap=gap,
        integer=integer,
        time_limit=time_limit,
        construct=construct,
        edge_costs=edge_costs,
        cost_budget=cost_budget,
        sense="max",
    )
    lower_bound = (
        int(max(0, np.ceil(min_res["lb"] - 1e-6)))
        if min_res["success"] or np.isfinite(min_res["lb"])
        else None
    )
    upper_bound = (
        int(max(0, np.floor(max_res["ub"] + 1e-6)))
        if max_res["success"] or np.isfinite(max_res["ub"])
        else None
    )
    return {
        "min_res": min_res,
        "max_res": max_res,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
    }
