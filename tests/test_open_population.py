"""Exactness tests with exhaustive brute-force oracle for open-population + mitosis solver."""

from __future__ import annotations

import itertools
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_HAS_ECK = (ROOT / "data" / "eck2026" / "mmc5.csv").exists()
sys.path.insert(0, str(ROOT / "src"))

from automaton_graph import solve_graph_bounds, solve_graph_min_returns  # noqa: E402
from biophysics import (  # noqa: E402
    build_velocity_graph,
    load_eck_complete45,
    load_eck_independent_calibration,
)
from trackbounds.automata import (  # noqa: E402
    EventAutomaton,
    count_lineage_events,
    get_automaton,
    persistence_automaton,
    reactivation_automaton,
    reversibility_automaton,
    switch_automaton,
)
from trackbounds.solver import (  # noqa: E402
    OpenTrackingGraph,
    solve_open_population,
    solve_open_population_bounds,
    verify_open_witness,
)


def _brute_force_feasible_events(
    graph: OpenTrackingGraph,
    automaton: EventAutomaton,
    division_inheritance: str,
    **budgets: Any,
) -> list[int]:
    """Enumerate every valid open-population + division tracking on tiny graphs."""
    T = graph.T
    ns = graph.frame_sizes

    move_targets: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    for (t_src, t_dst), (uv, c_arr) in graph.move_edges.items():
        for (u, v), c in zip(uv.tolist(), c_arr.tolist()):
            move_targets.setdefault((t_src, int(u)), []).append((t_dst, int(v), float(c)))

    div_targets: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for t in range(T - 1):
        uv, c_arr = graph.div_edges[t]
        for (u, v), c in zip(uv.tolist(), c_arr.tolist()):
            if graph.div_allowed[t][u]:
                div_targets.setdefault((t, int(u)), []).append((int(v), float(c)))

    # Enumerate node-by-node incoming/outgoing assignments frame by frame.
    events_found: list[int] = []
    # State tracked during DFS:
    # For each (t, u): whether covered by incoming move/div from < t, and parent_tid / tid.
    incoming_assign: list[list[tuple[str, int, int, float] | None]] = [
        [None] * ns[t] for t in range(T)
    ]  # ("move"|"div", t_src, u_src, cost)

    def _dfs(
        t: int,
        u: int,
        next_tid: int,
        node_tid: list[list[int]],
        track_parent: dict[int, int],
        counts: dict[str, Any],
    ) -> None:
        if t == T:
            # Verify budgets and count events.
            def _bad(key: str, val: float) -> bool:
                lim = budgets.get(key)
                return lim is not None and val > float(lim) + 1e-6

            if (
                _bad("max_interior_entries", counts["int_en"])
                or _bad("max_border_entries", counts["brd_en"])
                or _bad("max_total_entries", counts["tot_en"])
                or _bad("max_interior_exits", counts["int_ex"])
                or _bad("max_border_exits", counts["brd_ex"])
                or _bad("max_total_exits", counts["tot_ex"])
                or _bad("max_gaps", counts["gaps"])
                or _bad("max_divisions", counts["divs"])
                or _bad("cost_budget", counts["cost"])
            ):
                return
            min_d = budgets.get("min_divisions")
            if min_d is not None and counts["divs"] < float(min_d) - 1e-6:
                return

            rows = []
            for ft in range(T):
                for fu in range(ns[ft]):
                    tid = node_tid[ft][fu]
                    rows.append(
                        {
                            "t": ft,
                            "det_idx": fu,
                            "track_id": tid,
                            "parent_track_id": track_parent[tid],
                            "signal": int(graph.signals[ft][fu]),
                        }
                    )
            w_df = pd.DataFrame(rows)
            res = count_lineage_events(
                w_df, automaton=automaton, division_inheritance=division_inheritance
            )
            events_found.append(res["events"])
            return

        if u == ns[t]:
            _dfs(t + 1, 0, next_tid, node_tid, track_parent, counts)
            return

        # Step 1: Determine track_id at (t, u) from incoming assignment or birth.
        inc = incoming_assign[t][u]
        added_en = False
        if t == 0:
            tid = next_tid
            next_tid += 1
            track_parent[tid] = -1
        elif inc is None:
            if not graph.entry_allowed[t][u]:
                return
            tid = next_tid
            next_tid += 1
            track_parent[tid] = -1
            counts["tot_en"] += 1
            if graph.entry_is_border[t][u]:
                counts["brd_en"] += 1
            else:
                counts["int_en"] += 1
            added_en = True
        else:
            kind, t_src, u_src, _ = inc
            if kind == "move":
                tid = node_tid[t_src][u_src]
            else:
                tid = next_tid
                next_tid += 1
                track_parent[tid] = node_tid[t_src][u_src]

        node_tid[t][u] = tid

        # Step 2: Choose outgoing action at (t, u).
        if t == T - 1:
            _dfs(t, u + 1, next_tid, node_tid, track_parent, counts)
        else:
            # Option A: Exit
            if graph.exit_allowed[t][u]:
                counts["tot_ex"] += 1
                if graph.exit_is_border[t][u]:
                    counts["brd_ex"] += 1
                else:
                    counts["int_ex"] += 1
                _dfs(t, u + 1, next_tid, node_tid, track_parent, counts)
                counts["tot_ex"] -= 1
                if graph.exit_is_border[t][u]:
                    counts["brd_ex"] -= 1
                else:
                    counts["int_ex"] -= 1

            # Option B: Move edge
            for t_dst, v, cost in move_targets.get((t, u), []):
                if incoming_assign[t_dst][v] is not None:
                    continue
                incoming_assign[t_dst][v] = ("move", t, u, cost)
                is_gap = int((t_dst - t) >= 2)
                counts["gaps"] += is_gap
                counts["cost"] += cost
                _dfs(t, u + 1, next_tid, node_tid, track_parent, counts)
                counts["cost"] -= cost
                counts["gaps"] -= is_gap
                incoming_assign[t_dst][v] = None

            # Option C: Divide into 2 distinct daughters at t + 1
            dlist = div_targets.get((t, u), [])
            if graph.div_allowed[t][u] and len(dlist) >= 2:
                for (v1, c1), (v2, c2) in itertools.combinations(dlist, 2):
                    if v1 == v2:
                        continue
                    if incoming_assign[t + 1][v1] is not None or incoming_assign[t + 1][v2] is not None:
                        continue
                    incoming_assign[t + 1][v1] = ("div", t, u, c1)
                    incoming_assign[t + 1][v2] = ("div", t, u, c2)
                    counts["divs"] += 1
                    counts["cost"] += c1 + c2
                    _dfs(t, u + 1, next_tid, node_tid, track_parent, counts)
                    counts["cost"] -= c1 + c2
                    counts["divs"] -= 1
                    incoming_assign[t + 1][v1] = None
                    incoming_assign[t + 1][v2] = None

        node_tid[t][u] = -1
        if tid in track_parent and (t == 0 or inc is None or inc[0] == "div"):
            del track_parent[tid]
        if added_en:
            counts["tot_en"] -= 1
            if graph.entry_is_border[t][u]:
                counts["brd_en"] -= 1
            else:
                counts["int_en"] -= 1

    node_tid = [[-1] * ns[t] for t in range(T)]
    counts = {
        "int_en": 0,
        "brd_en": 0,
        "tot_en": 0,
        "int_ex": 0,
        "brd_ex": 0,
        "tot_ex": 0,
        "gaps": 0,
        "divs": 0,
        "cost": 0.0,
    }
    _dfs(0, 0, 1, node_tid, {}, counts)
    return events_found


def _make_random_open_graph(
    rng: np.random.Generator, T: int = 4, ns: list[int] | None = None
) -> OpenTrackingGraph:
    if ns is None:
        ns = [int(rng.integers(2, 4)) for _ in range(T)]
    signals = [rng.integers(0, 2, size=ns[t], dtype=np.int32) for t in range(T)]
    entry_allowed = [
        np.ones(ns[t], dtype=bool) if t == 0 else (rng.random(ns[t]) < 0.65)
        for t in range(T)
    ]
    entry_is_border = [rng.random(ns[t]) < 0.5 for t in range(T)]
    exit_allowed = [
        np.ones(ns[t], dtype=bool) if t == T - 1 else (rng.random(ns[t]) < 0.65)
        for t in range(T)
    ]
    exit_is_border = [rng.random(ns[t]) < 0.5 for t in range(T)]
    div_allowed = [rng.random(ns[t]) < 0.55 for t in range(T - 1)]

    move_edges: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for t_src in range(T - 1):
        for dt in (1, 2):
            t_dst = t_src + dt
            if t_dst >= T:
                continue
            prob = 0.7 if dt == 1 else 0.3
            pairs = []
            costs = []
            for u in range(ns[t_src]):
                for v in range(ns[t_dst]):
                    if rng.random() < prob:
                        pairs.append((u, v))
                        costs.append(float(rng.uniform(0.2, 2.0)))
            if pairs:
                move_edges[(t_src, t_dst)] = (
                    np.array(pairs, dtype=np.int32),
                    np.array(costs, dtype=np.float64),
                )

    div_edges: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(T - 1):
        pairs = []
        costs = []
        for u in range(ns[t]):
            for v in range(ns[t + 1]):
                if rng.random() < 0.65:
                    pairs.append((u, v))
                    costs.append(float(rng.uniform(0.3, 2.5)))
        if pairs:
            div_edges.append(
                (np.array(pairs, dtype=np.int32), np.array(costs, dtype=np.float64))
            )
        else:
            div_edges.append((np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float64)))

    return OpenTrackingGraph(
        signals=signals,
        move_edges=move_edges,
        div_edges=div_edges,
        entry_allowed=entry_allowed,
        entry_is_border=entry_is_border,
        exit_allowed=exit_allowed,
        exit_is_border=exit_is_border,
        div_allowed=div_allowed,
    )


def test_exhaustive_brute_force_oracle():
    rng = np.random.default_rng(202612)
    automata = [
        reactivation_automaton(gap=1),
        switch_automaton(0, 1),
        reversibility_automaton(1, 0, gap=1),
        persistence_automaton(length=2, target_val=1),
    ]
    checked_feasible = 0
    checked_infeasible = 0

    for idx in range(28):
        T = 4 if idx < 22 else 3
        ns = [int(rng.integers(2, 4)) for _ in range(T)]
        if idx % 7 == 0 and T == 4:
            # Include an empty intermediate frame N_1 == 0!
            ns[1] = 0
        graph = _make_random_open_graph(rng, T=T, ns=ns)
        aut = automata[idx % len(automata)]
        inh = "inherit" if (idx // 4) % 2 == 0 else "reset"

        budgets: dict[str, Any] = {}
        if idx % 3 == 0:
            budgets["max_interior_entries"] = int(rng.integers(0, 3))
            budgets["max_border_exits"] = int(rng.integers(0, 3))
        if idx % 4 == 1:
            budgets["max_gaps"] = int(rng.integers(0, 2))
            budgets["max_divisions"] = int(rng.integers(0, 3))
        if idx % 5 == 2:
            budgets["min_divisions"] = 1
            budgets["cost_budget"] = float(rng.uniform(2.5, 9.0))
        if idx % 6 == 4:
            budgets["max_total_entries"] = 2
            budgets["max_total_exits"] = 2

        oracle_vals = _brute_force_feasible_events(
            graph, automaton=aut, division_inheritance=inh, **budgets
        )

        milp_bounds = solve_open_population_bounds(
            graph,
            automaton=aut,
            division_inheritance=inh,
            integer=True,
            construct=True,
            time_limit=20.0,
            **budgets,
        )
        lp_bounds = solve_open_population_bounds(
            graph,
            automaton=aut,
            division_inheritance=inh,
            integer=False,
            construct=False,
            time_limit=20.0,
            **budgets,
        )

        if len(oracle_vals) == 0:
            checked_infeasible += 1
            assert not milp_bounds["min_res"]["success"], f"idx={idx}: expected infeasible"
            assert not lp_bounds["min_res"]["success"], f"idx={idx}: expected LP infeasible"
        else:
            checked_feasible += 1
            b_min, b_max = min(oracle_vals), max(oracle_vals)
            m_min = milp_bounds["min_res"]
            m_max = milp_bounds["max_res"]
            assert m_min["success"] and m_max["success"], f"idx={idx} MILP failed"
            assert int(round(m_min["obj"])) == b_min, (
                f"idx={idx} ({aut.name}, {inh}): MILP min {m_min['obj']} != oracle {b_min}"
            )
            assert int(round(m_max["obj"])) == b_max, (
                f"idx={idx} ({aut.name}, {inh}): MILP max {m_max['obj']} != oracle {b_max}"
            )
            assert lp_bounds["lower_bound"] <= b_min
            assert lp_bounds["upper_bound"] >= b_max

            verify_open_witness(
                graph,
                m_min["witness_df"],
                automaton=aut,
                division_inheritance=inh,
                expected_events=b_min,
                **budgets,
            )
            verify_open_witness(
                graph,
                m_max["witness_df"],
                automaton=aut,
                division_inheritance=inh,
                expected_events=b_max,
                **budgets,
            )

    assert checked_feasible >= 12 and checked_infeasible >= 2


def test_closed_graph_equivalence_with_automaton_graph():
    rng = np.random.default_rng(9876)
    for i in range(8):
        T = int(rng.integers(6, 11))
        N = int(rng.integers(5, 10))
        gap = 1 if i % 2 == 0 else 3
        sig = rng.integers(0, 2, size=(T, N), dtype=np.int8)
        edges = []
        costs = []
        all_pairs = np.stack(
            np.meshgrid(np.arange(N, dtype=np.int32), np.arange(N, dtype=np.int32), indexing="ij"),
            axis=-1,
        ).reshape(-1, 2)
        for _ in range(T - 1):
            keep = rng.random(len(all_pairs)) < 0.55
            # Always keep identity edge so closed tracking is feasible
            keep[np.arange(N) * N + np.arange(N)] = True
            edges.append(all_pairs[keep])
            costs.append(rng.uniform(0.1, 2.0, size=int(keep.sum())))

        budget = float(sum(float(c.mean()) * N for c in costs)) * 1.1
        closed_bounds = solve_graph_bounds(
            sig,
            edges,
            gap=gap,
            integer=True,
            edge_costs=costs,
            cost_budget=budget,
            time_limit=20.0,
        )
        open_g = OpenTrackingGraph(
            signals=[sig[t] for t in range(T)],
            move_edges={(t, t + 1): (edges[t], costs[t]) for t in range(T - 1)},
            div_edges=[(np.empty((0, 2), dtype=np.int32), np.empty(0)) for _ in range(T - 1)],
            entry_allowed=[
                np.ones(N, dtype=bool) if t == 0 else np.zeros(N, dtype=bool)
                for t in range(T)
            ],
            entry_is_border=[np.zeros(N, dtype=bool) for _ in range(T)],
            exit_allowed=[
                np.ones(N, dtype=bool) if t == T - 1 else np.zeros(N, dtype=bool)
                for t in range(T)
            ],
            exit_is_border=[np.zeros(N, dtype=bool) for _ in range(T)],
            div_allowed=[np.zeros(N, dtype=bool) for _ in range(T - 1)],
        )
        aut = reactivation_automaton(gap=gap)
        open_bounds = solve_open_population_bounds(
            open_g,
            automaton=aut,
            integer=True,
            construct=True,
            cost_budget=budget,
            time_limit=20.0,
        )
        assert closed_bounds["lower_bound"] == open_bounds["lower_bound"]
        assert closed_bounds["upper_bound"] == open_bounds["upper_bound"]
        assert closed_bounds["lower_bound"] <= closed_bounds["upper_bound"]


@pytest.mark.skipif(not _HAS_ECK, reason="Requires downloaded data/eck2026")
def test_complete45_closed_min_and_max():
    data_dir = ROOT / "data" / "eck2026"
    c45 = load_eck_complete45(data_dir)
    cal = load_eck_independent_calibration(data_dir)
    v_max = cal["other56"]["3D_ZYX"]["max"]

    for stride in (1, 2, 3):
        sig = c45["signals"][::stride]
        pos3d = c45["pos3d"][::stride]
        scans = c45["scans"][::stride]
        edges = build_velocity_graph(pos3d, scans, v_max)
        bounds = solve_graph_bounds(sig, edges, gap=3, integer=False, time_limit=20.0)
        from automaton_graph import count_returns_matrix

        true_ret = count_returns_matrix(sig.T, gap=3)
        assert bounds["lower_bound"] is not None and bounds["upper_bound"] is not None
        assert bounds["lower_bound"] <= true_ret <= bounds["upper_bound"]
        if stride == 1:
            assert bounds["lower_bound"] == 31 and bounds["upper_bound"] >= 40


def test_automata_lineage_inheritance_and_zero_based_track_id():
    # Track 0 (mother) goes 1 -> 0 at t=0,1; splits at t=1 into daughter 1 (0, 1) and daughter 2 (0, 0) at t=2,3.
    # Under reactivation(gap=1):
    # - inherit: daughter 1 sees mother end q=2 (seen 1 followed by one 0), then t=2 gives 0 (stays q=2),
    #   then t=3 gives 1 -> reactivates (+1)! Daughter 2 never hits 1 (0). Total = 1.
    # - reset: daughter 1 starts fresh at t=2 with 0, then t=3 gives 1 -> switch only, no reactivation. Total = 0.
    df = pd.DataFrame(
        [
            {"t": 0, "track_id": 0, "parent_track_id": -1, "signal": 1},
            {"t": 1, "track_id": 0, "parent_track_id": -1, "signal": 0},
            {"t": 2, "track_id": 1, "parent_track_id": 0, "signal": 0},
            {"t": 3, "track_id": 1, "parent_track_id": 0, "signal": 1},
            {"t": 2, "track_id": 2, "parent_track_id": 0, "signal": 0},
            {"t": 3, "track_id": 2, "parent_track_id": 0, "signal": 0},
        ]
    )
    aut = reactivation_automaton(gap=1)
    assert count_lineage_events(df, aut, division_inheritance="inherit")["events"] == 1
    assert count_lineage_events(df, aut, division_inheritance="reset")["events"] == 0

    # Persistence(length=1) triggers immediately at root t=0 if signal == 1
    p1 = get_automaton("persistence", length=1, target_val=1)
    assert count_lineage_events(df, p1, division_inheritance="inherit")["events"] == 1
    assert count_lineage_events(df, p1, division_inheritance="reset")["events"] == 2

    # Switch 0 -> 1 on isolated track 1 starts at 0 -> 1
    sw = get_automaton("switch", from_val=0, to_val=1)
    assert count_lineage_events(df, sw, division_inheritance="inherit")["events"] == 1


def test_unconstrained_birth_death_triviality_and_infeasible_guards():
    # Two stationary cells over 5 frames where cell 0 reactivates (1 0 0 0 1) and cell 1 stays 0.
    T, N = 5, 2
    sig = [
        np.array([1, 0], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
    ]
    aut = reactivation_automaton(gap=3)

    # Disallow interior entries/exits and give identity edges only -> forced lower_bound == 1.
    id_edges = {(t, t + 1): (np.array([[0, 0], [1, 1]], dtype=np.int32), np.zeros(2)) for t in range(T - 1)}
    empty_div = [(np.empty((0, 2), dtype=np.int32), np.empty(0)) for _ in range(T - 1)]
    closed_g = OpenTrackingGraph(
        signals=sig,
        move_edges=id_edges,
        div_edges=empty_div,
        entry_allowed=[np.ones(N, dtype=bool) if t == 0 else np.zeros(N, dtype=bool) for t in range(T)],
        entry_is_border=[np.zeros(N, dtype=bool) for _ in range(T)],
        exit_allowed=[np.ones(N, dtype=bool) if t == T - 1 else np.zeros(N, dtype=bool) for t in range(T)],
        exit_is_border=[np.zeros(N, dtype=bool) for _ in range(T)],
        div_allowed=[np.zeros(N, dtype=bool) for _ in range(T - 1)],
    )
    res_closed = solve_open_population_bounds(closed_g, aut, integer=True, construct=True)
    assert res_closed["lower_bound"] == 1 and res_closed["upper_bound"] == 1

    # Enable unconstrained interior entries and exits -> trivial lower_bound == 0!
    open_unconstrained = OpenTrackingGraph(
        signals=sig,
        move_edges=id_edges,
        div_edges=empty_div,
        entry_allowed=[np.ones(N, dtype=bool) for _ in range(T)],
        entry_is_border=[np.zeros(N, dtype=bool) for _ in range(T)],
        exit_allowed=[np.ones(N, dtype=bool) for t in range(T)],
        exit_is_border=[np.zeros(N, dtype=bool) for _ in range(T)],
        div_allowed=[np.zeros(N, dtype=bool) for _ in range(T - 1)],
    )
    res_triv = solve_open_population_bounds(open_unconstrained, aut, integer=True, construct=True)
    assert res_triv["lower_bound"] == 0
    verify_open_witness(open_unconstrained, res_triv["min_res"]["witness_df"], aut, expected_events=0)

    # Disallowed division (min_divisions > possible) -> infeasible!
    res_inf = solve_open_population(closed_g, aut, integer=False, min_divisions=1)
    assert not res_inf["success"]

    # Dead-end detection with exit_allowed=False -> infeasible!
    broken_edges = dict(id_edges)
    broken_edges[(2, 3)] = (np.array([[1, 1]], dtype=np.int32), np.zeros(1))
    broken_g = OpenTrackingGraph(
        signals=sig,
        move_edges=broken_edges,
        div_edges=empty_div,
        entry_allowed=closed_g.entry_allowed,
        entry_is_border=closed_g.entry_is_border,
        exit_allowed=closed_g.exit_allowed,
        exit_is_border=closed_g.exit_is_border,
        div_allowed=closed_g.div_allowed,
    )
    assert not solve_open_population(broken_g, aut, integer=False)["success"]

