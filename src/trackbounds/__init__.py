"""trackbounds: Certified [min, max] intervals for single-cell tracking robustness."""

from __future__ import annotations

from trackbounds.audit import AuditResult, audit_tracks
from trackbounds.automata import (
    EventAutomaton,
    count_lineage_events,
    get_automaton,
    persistence_automaton,
    reactivation_automaton,
    reversibility_automaton,
    switch_automaton,
)
from trackbounds.graph import (
    build_open_velocity_graph,
    calibrate_from_tracks,
    compute_border_mask,
    infer_fov_bounds,
)
from trackbounds.io import laptrack_to_dataframe, load_tracks, save_witness_csv
from trackbounds.solver import (
    OpenTrackingGraph,
    solve_open_population,
    solve_open_population_bounds,
    verify_open_witness,
)

__all__ = [
    "AuditResult",
    "EventAutomaton",
    "OpenTrackingGraph",
    "audit_tracks",
    "build_open_velocity_graph",
    "calibrate_from_tracks",
    "compute_border_mask",
    "count_lineage_events",
    "get_automaton",
    "infer_fov_bounds",
    "laptrack_to_dataframe",
    "load_tracks",
    "persistence_automaton",
    "reactivation_automaton",
    "reversibility_automaton",
    "save_witness_csv",
    "solve_open_population",
    "solve_open_population_bounds",
    "switch_automaton",
    "verify_open_witness",
]
