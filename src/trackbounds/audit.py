"""High-level tracking-robustness auditing API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from trackbounds.automata import EventAutomaton, count_lineage_events
from trackbounds.graph import build_open_velocity_graph, calibrate_from_tracks
from trackbounds.solver import solve_open_population_bounds, verify_open_witness


@dataclass
class AuditResult:
    """Structured result of a certified [lower_bound, upper_bound] tracking audit."""

    query: str
    division_inheritance: str
    n_frames: int
    n_detections: int
    reported_events: int | None
    reported_stats: dict[str, int] | None
    lower_bound: int | None
    upper_bound: int | None
    exact_integer: bool
    verdict: str
    calibration_source: str
    parameters: dict[str, Any]
    min_runtime_sec: float
    max_runtime_sec: float
    min_res: dict[str, Any] = field(repr=False)
    max_res: dict[str, Any] = field(repr=False)
    indexed_df: pd.DataFrame | None = field(default=None, repr=False)
    graph: Any = field(default=None, repr=False)
    witness_min_path: str | None = None
    witness_max_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit summary into JSON-safe dictionary."""
        return {
            "query": self.query,
            "division_inheritance": self.division_inheritance,
            "n_frames": self.n_frames,
            "n_detections": self.n_detections,
            "reported_events": self.reported_events,
            "reported_stats": self.reported_stats,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "exact_integer": self.exact_integer,
            "verdict": self.verdict,
            "calibration_source": self.calibration_source,
            "parameters": _json_safe(self.parameters),
            "min_runtime_sec": round(self.min_runtime_sec, 4),
            "max_runtime_sec": round(self.max_runtime_sec, 4),
            "min_optimal": bool(self.min_res.get("optimal", False)),
            "max_optimal": bool(self.max_res.get("optimal", False)),
            "min_raw_dual": _json_safe(self.min_res.get("raw_dual_bound")),
            "max_raw_dual": _json_safe(self.max_res.get("raw_dual_bound")),
            "witness_min_path": self.witness_min_path,
            "witness_max_path": self.witness_max_path,
        }

    def summary_table(self) -> str:
        """Render concise human-readable audit report."""
        lines = [
            f"trackbounds audit | query={self.query} | div_mode={self.division_inheritance}",
            f"  Frames / Detections : {self.n_frames} frames, {self.n_detections} detections",
        ]
        if self.reported_events is not None:
            rep_extra = ""
            if self.reported_stats:
                rep_extra = (
                    f" (tracks={self.reported_stats['n_tracks']}, "
                    f"divs={self.reported_stats['n_divisions']}, "
                    f"gaps={self.reported_stats['n_gaps']}, "
                    f"entries={self.reported_stats['n_entries']}, "
                    f"exits={self.reported_stats['n_exits']})"
                )
            lines.append(f"  Tracker Reported    : {self.reported_events}{rep_extra}")
        else:
            lines.append("  Tracker Reported    : N/A (unlabeled detections)")

        if self.lower_bound is not None and self.upper_bound is not None:
            mode_tag = "MILP" if self.exact_integer else "LP certified"
            lines.append(
                f"  Certified Interval  : [{self.lower_bound}, {self.upper_bound}] "
                f"({mode_tag}, {self.min_runtime_sec + self.max_runtime_sec:.2f}s)"
            )
        else:
            lines.append("  Certified Interval  : INFEASIBLE")

        lines.append(f"  Verdict             : {self.verdict}")
        lines.append(f"  Calibration         : {self.calibration_source}")
        p = self.parameters
        lines.append(
            f"  Kinematics          : v_max={p.get('v_max')}, r_div={p.get('r_div')}, "
            f"max_gap={p.get('max_gap')}, border_margin={p.get('border_margin')}, "
            f"cost_budget={p.get('cost_budget')}"
        )
        if self.witness_min_path or self.witness_max_path:
            lines.append(
                f"  Witnesses           : min={self.witness_min_path} | max={self.witness_max_path}"
            )
        return "\n".join(lines)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (tuple, list)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return obj


def _classify_verdict(
    reported: int | None, lb: int | None, ub: int | None
) -> str:
    if lb is None or ub is None:
        return "INFEASIBLE"
    if reported is not None and (reported < lb or reported > ub):
        return "TRACKER_INFEASIBLE"
    if ub == 0:
        return "CERTIFIED_ZERO"
    if lb == 0:
        if reported is not None and reported > 0:
            return "UNIDENTIFIABLE_ZERO_COMPATIBLE"
        return "UNIDENTIFIABLE"
    denom = max(1, reported if reported is not None else ub)
    rel_width = (ub - lb) / denom
    if rel_width <= 0.25:
        return "CERTIFIED_TIGHT"
    return "CERTIFIED_POSITIVE_WIDE"


def audit_tracks(
    tracks_df: pd.DataFrame,
    coord_cols: Sequence[str],
    automaton: EventAutomaton,
    calib_df: pd.DataFrame | None = None,
    division_inheritance: str = "inherit",
    frame_col: str = "t",
    track_col: str = "track_id",
    parent_col: str = "parent_track_id",
    signal_col: str = "signal",
    time_col: str | None = None,
    v_max: float | None = None,
    r_div: float | None = None,
    v_div_max: float | None = None,
    v_mean: float | None = None,
    kappa: float = 1.0,
    kappa_mean: float = 1.0,
    max_gap: int = 1,
    v_gap_max: float | None = None,
    border_margin: float | Sequence[float] | None = None,
    fov_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    allow_border_entry: bool = True,
    allow_border_exit: bool = True,
    allow_interior_entry: bool = False,
    allow_interior_exit: bool = False,
    allow_divisions: bool = False,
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
    integer: bool = False,
    construct: bool = False,
    time_limit: float = 30.0,
    shuffle_seed: int | None = 0,
    verify_witnesses: bool = True,
) -> AuditResult:
    """Compute tracker event count and certified [min, max] bounds under feasible re-trackings."""
    has_tracks = track_col in tracks_df.columns
    if has_tracks:
        reported_stats = count_lineage_events(
            tracks_df,
            automaton=automaton,
            division_inheritance=division_inheritance,
            track_col=track_col,
            parent_col=parent_col,
            frame_col=frame_col,
            signal_col=signal_col,
        )
        reported_events: int | None = reported_stats["events"]
    else:
        reported_stats = None
        reported_events = None

    # Calibrate physical parameters if not explicitly specified.
    calib_source = "explicit"
    calib_info: dict[str, Any] | None = None
    if calib_df is not None:
        calib_source = "out_of_sample"
        calib_info = calibrate_from_tracks(
            calib_df,
            coord_cols=coord_cols,
            frame_col=frame_col,
            track_col=track_col,
            parent_col=parent_col,
            time_col=time_col,
        )
    elif v_max is None or (allow_divisions and r_div is None and v_div_max is None):
        if not has_tracks:
            raise ValueError(
                "v_max (and r_div if dividing) must be specified when tracks_df lacks track_id and calib_df is None"
            )
        calib_source = "in_sample_warning"
        calib_info = calibrate_from_tracks(
            tracks_df,
            coord_cols=coord_cols,
            frame_col=frame_col,
            track_col=track_col,
            parent_col=parent_col,
            time_col=time_col,
        )

    eff_v_max = (
        float(v_max)
        if v_max is not None
        else float(calib_info["step_speed"]["max"]) * float(kappa)  # type: ignore[index]
    )
    eff_r_div = r_div
    if allow_divisions and eff_r_div is None and v_div_max is None:
        dmax = calib_info["div_dist"]["max"] if calib_info is not None else float("nan")
        if np.isfinite(dmax):
            eff_r_div = float(dmax) * float(kappa)
        else:
            eff_r_div = eff_v_max

    eff_v_gap = v_gap_max
    if max_gap > 1 and eff_v_gap is None and calib_info is not None:
        gmax = calib_info["gap_speed"]["max"]
        if np.isfinite(gmax):
            eff_v_gap = max(eff_v_max, float(gmax) * float(kappa))

    graph, indexed_df = build_open_velocity_graph(
        df=tracks_df,
        coord_cols=coord_cols,
        signal_col=signal_col,
        frame_col=frame_col,
        v_max=eff_v_max,
        r_div=eff_r_div,
        v_div_max=v_div_max,
        max_gap=max_gap,
        v_gap_max=eff_v_gap,
        border_margin=border_margin,
        fov_bounds=fov_bounds,
        allow_border_entry=allow_border_entry,
        allow_border_exit=allow_border_exit,
        allow_interior_entry=allow_interior_entry,
        allow_interior_exit=allow_interior_exit,
        allow_divisions=allow_divisions,
        time_col=time_col,
        shuffle_seed=shuffle_seed,
    )

    eff_cost_budget = cost_budget
    if eff_cost_budget is None and v_mean is not None:
        n_after_t0 = sum(graph.frame_sizes[1:]) if graph.T > 1 else 0
        eff_cost_budget = float(v_mean) * float(kappa_mean) * float(n_after_t0)

    budgets: dict[str, Any] = {
        "max_interior_entries": max_interior_entries,
        "max_border_entries": max_border_entries,
        "max_total_entries": max_total_entries,
        "max_interior_exits": max_interior_exits,
        "max_border_exits": max_border_exits,
        "max_total_exits": max_total_exits,
        "max_gaps": max_gaps,
        "max_divisions": max_divisions,
        "min_divisions": min_divisions,
        "cost_budget": eff_cost_budget,
    }

    bounds = solve_open_population_bounds(
        graph=graph,
        automaton=automaton,
        division_inheritance=division_inheritance,
        integer=integer,
        construct=construct,
        time_limit=time_limit,
        **budgets,
    )

    if verify_witnesses and integer and construct:
        for res_side in (bounds["min_res"], bounds["max_res"]):
            if "witness_df" in res_side and (
                res_side["optimal"] or np.isfinite(res_side["obj"])
            ):
                verify_open_witness(
                    graph=graph,
                    witness_df=res_side["witness_df"],
                    automaton=automaton,
                    division_inheritance=division_inheritance,
                    expected_events=int(round(res_side["obj"])),
                    **budgets,
                )

    lb = bounds["lower_bound"]
    ub = bounds["upper_bound"]
    verdict = _classify_verdict(reported_events, lb, ub)

    return AuditResult(
        query=automaton.name,
        division_inheritance=division_inheritance,
        n_frames=graph.T,
        n_detections=sum(graph.frame_sizes),
        reported_events=reported_events,
        reported_stats=reported_stats,
        lower_bound=lb,
        upper_bound=ub,
        exact_integer=bool(
            integer and bounds["min_res"]["optimal"] and bounds["max_res"]["optimal"]
        ),
        verdict=verdict,
        calibration_source=calib_source,
        parameters={
            "v_max": eff_v_max,
            "r_div": eff_r_div,
            "v_div_max": v_div_max,
            "v_gap_max": eff_v_gap,
            "v_mean": v_mean,
            "kappa": kappa,
            "kappa_mean": kappa_mean,
            "max_gap": max_gap,
            "border_margin": border_margin,
            "allow_border_entry": allow_border_entry,
            "allow_border_exit": allow_border_exit,
            "allow_interior_entry": allow_interior_entry,
            "allow_interior_exit": allow_interior_exit,
            "allow_divisions": allow_divisions,
            **budgets,
        },
        min_runtime_sec=float(bounds["min_res"]["runtime_sec"]),
        max_runtime_sec=float(bounds["max_res"]["runtime_sec"]),
        min_res=bounds["min_res"],
        max_res=bounds["max_res"],
        indexed_df=indexed_df,
        graph=graph,
    )
