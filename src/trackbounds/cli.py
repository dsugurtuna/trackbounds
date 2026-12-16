"""Command-line interface for trackbounds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from trackbounds.audit import audit_tracks
from trackbounds.automata import get_automaton
from trackbounds.io import load_tracks, save_witness_csv


def _parse_float_or_tuple(raw: str | None) -> float | tuple[float, ...] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) == 1:
        return float(parts[0])
    return tuple(float(p) for p in parts)


def _parse_fov_bounds(raw: str | None) -> tuple[list[float], list[float]] | None:
    if raw is None:
        return None
    # Expect "lo0,lo1[,lo2]:hi0,hi1[,hi2]"
    if ":" not in raw:
        raise ValueError("--fov-bounds must be 'lo0,lo1,...:hi0,hi1,...'")
    lo_s, hi_s = raw.split(":", 1)
    lo = [float(x.strip()) for x in lo_s.split(",")]
    hi = [float(x.strip()) for x in hi_s.split(",")]
    if len(lo) != len(hi):
        raise ValueError("Mismatched dimension counts in --fov-bounds")
    return (lo, hi)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trackbounds",
        description="Compute certified [min, max] intervals for downstream biological events across all feasible trackings.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "audit",
        help="Audit a tracking CSV/table against physical feasibility constraints.",
    )
    p.add_argument("tracks_csv", type=Path, help="Input tracking table (.csv, .tsv, .parquet).")
    p.add_argument(
        "--format",
        default="auto",
        choices=["auto", "laptrack", "ultrack", "ctc", "generic"],
        help="Input table schema (default: auto).",
    )
    p.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help="Optional LapTrack split_df CSV or CTC man_track.txt file.",
    )
    p.add_argument(
        "--calib-file",
        type=Path,
        default=None,
        help="Optional separate ground-truth tracking file for out-of-sample calibration.",
    )
    p.add_argument(
        "--calib-split-csv",
        type=Path,
        default=None,
        help="Optional split/man_track file paired with --calib-file.",
    )
    p.add_argument("--signal-col", default=None, help="Signal / readout column name.")
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Binarize continuous signal via signal >= threshold.",
    )
    p.add_argument(
        "--invert-threshold",
        action="store_true",
        help="Binarize via signal <= threshold instead of >=.",
    )
    p.add_argument(
        "--coord-cols",
        default=None,
        help="Comma-separated spatial coordinate columns (e.g. 'y,x' or 'z,y,x').",
    )
    p.add_argument("--frame-col", default=None, help="Frame index column override.")
    p.add_argument("--track-col", default=None, help="Track ID column override.")
    p.add_argument("--parent-col", default=None, help="Parent track ID column override.")
    p.add_argument(
        "--query",
        default="reactivation",
        choices=["reactivation", "switch", "reversibility", "persistence"],
        help="Biological trajectory query automaton (default: reactivation).",
    )
    p.add_argument("--gap", type=int, default=3, help="Zero-run gap for reactivation/reversibility.")
    p.add_argument("--from-val", type=int, default=0, help="Start symbol for switch query.")
    p.add_argument("--to-val", type=int, default=1, help="Target symbol for switch query.")
    p.add_argument("--start-val", type=int, default=1, help="Start/return symbol for reversibility.")
    p.add_argument("--mid-val", type=int, default=0, help="Intermediate symbol for reversibility.")
    p.add_argument("--length", type=int, default=3, help="Run length for persistence query.")
    p.add_argument("--target-val", type=int, default=1, help="Target symbol for persistence.")
    p.add_argument("--alphabet-size", type=int, default=2, help="Discrete symbol alphabet size.")
    p.add_argument(
        "--division-inheritance",
        default="inherit",
        choices=["inherit", "reset"],
        help="Whether daughters inherit mother's automaton state or reset (default: inherit).",
    )
    p.add_argument("--v-max", type=float, default=None, help="Max 1-step nuclear speed.")
    p.add_argument("--r-div", type=float, default=None, help="Max mother-daughter separation.")
    p.add_argument("--v-div-max", type=float, default=None, help="Max division speed scaling with dt.")
    p.add_argument("--v-mean", type=float, default=None, help="Mean speed limit for L1 budget.")
    p.add_argument("--kappa", type=float, default=1.0, help="Safety multiplier for calibrated limits.")
    p.add_argument("--kappa-mean", type=float, default=1.0, help="Safety multiplier for v_mean budget.")
    p.add_argument("--max-gap", type=int, default=1, help="Max frame jump for gap-closing (1=none).")
    p.add_argument("--v-gap-max", type=float, default=None, help="Max speed during gap jumps.")
    p.add_argument(
        "--border-margin",
        default=None,
        help="FOV border margin (scalar or comma-separated per axis).",
    )
    p.add_argument(
        "--fov-bounds",
        default=None,
        help="Explicit FOV bounds 'lo0,lo1,...:hi0,hi1,...' (else inferred from data).",
    )
    p.add_argument("--no-border-entry", action="store_true", help="Disallow border track entries.")
    p.add_argument("--no-border-exit", action="store_true", help="Disallow border track exits.")
    p.add_argument("--allow-interior-entry", action="store_true", help="Allow interior track entries.")
    p.add_argument("--allow-interior-exit", action="store_true", help="Allow interior track exits.")
    p.add_argument("--allow-divisions", action="store_true", help="Enable 1->2 mitosis events.")
    p.add_argument("--max-interior-entries", type=float, default=None)
    p.add_argument("--max-border-entries", type=float, default=None)
    p.add_argument("--max-total-entries", type=float, default=None)
    p.add_argument("--max-interior-exits", type=float, default=None)
    p.add_argument("--max-border-exits", type=float, default=None)
    p.add_argument("--max-total-exits", type=float, default=None)
    p.add_argument("--max-gaps", type=float, default=None)
    p.add_argument("--max-divisions", type=float, default=None)
    p.add_argument("--min-divisions", type=float, default=None)
    p.add_argument("--cost-budget", type=float, default=None)
    p.add_argument("--milp", action="store_true", help="Solve exact integer MILPs instead of LP.")
    p.add_argument("--time-limit", type=float, default=30.0, help="HiGHS solver timeout per bound (s).")
    p.add_argument(
        "--witness-dir",
        type=Path,
        default=None,
        help="Directory to write verified witness_min.csv and witness_max.csv (implies --milp).",
    )
    p.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "audit":
        coord_cols = (
            [c.strip() for c in args.coord_cols.split(",")]
            if args.coord_cols is not None
            else None
        )
        loaded = load_tracks(
            path=args.tracks_csv,
            fmt=args.format,
            split_csv=args.split_csv,
            coord_cols=coord_cols,
            signal_col=args.signal_col,
            threshold=args.threshold,
            invert_threshold=args.invert_threshold,
            frame_col=args.frame_col,
            track_col=args.track_col,
            parent_col=args.parent_col,
        )
        calib_df = None
        if args.calib_file is not None:
            calib_loaded = load_tracks(
                path=args.calib_file,
                fmt="auto",
                split_csv=args.calib_split_csv,
                coord_cols=loaded["coord_cols"],
                frame_col=args.frame_col,
                track_col=args.track_col,
                parent_col=args.parent_col,
                require_signal=False,
            )
            calib_df = calib_loaded["df"]

        aut = get_automaton(
            args.query,
            gap=args.gap,
            from_val=args.from_val,
            to_val=args.to_val,
            start_val=args.start_val,
            mid_val=args.mid_val,
            length=args.length,
            target_val=args.target_val,
            alphabet_size=args.alphabet_size,
        )
        solve_milp = bool(args.milp or args.witness_dir is not None)
        construct = bool(args.witness_dir is not None)

        res = audit_tracks(
            tracks_df=loaded["df"],
            coord_cols=loaded["coord_cols"],
            automaton=aut,
            calib_df=calib_df,
            division_inheritance=args.division_inheritance,
            v_max=args.v_max,
            r_div=args.r_div,
            v_div_max=args.v_div_max,
            v_mean=args.v_mean,
            kappa=args.kappa,
            kappa_mean=args.kappa_mean,
            max_gap=args.max_gap,
            v_gap_max=args.v_gap_max,
            border_margin=_parse_float_or_tuple(args.border_margin),
            fov_bounds=_parse_fov_bounds(args.fov_bounds),
            allow_border_entry=not args.no_border_entry,
            allow_border_exit=not args.no_border_exit,
            allow_interior_entry=args.allow_interior_entry,
            allow_interior_exit=args.allow_interior_exit,
            allow_divisions=args.allow_divisions,
            max_interior_entries=args.max_interior_entries,
            max_border_entries=args.max_border_entries,
            max_total_entries=args.max_total_entries,
            max_interior_exits=args.max_interior_exits,
            max_border_exits=args.max_border_exits,
            max_total_exits=args.max_total_exits,
            max_gaps=args.max_gaps,
            max_divisions=args.max_divisions,
            min_divisions=args.min_divisions,
            cost_budget=args.cost_budget,
            integer=solve_milp,
            construct=construct,
            time_limit=args.time_limit,
        )

        if args.witness_dir is not None and res.indexed_df is not None:
            wdir = Path(args.witness_dir)
            if "witness_df" in res.min_res:
                p_min = save_witness_csv(
                    res.min_res["witness_df"],
                    res.indexed_df,
                    loaded["coord_cols"],
                    wdir / "witness_min.csv",
                )
                res.witness_min_path = str(p_min)
            if "witness_df" in res.max_res:
                p_max = save_witness_csv(
                    res.max_res["witness_df"],
                    res.indexed_df,
                    loaded["coord_cols"],
                    wdir / "witness_max.csv",
                )
                res.witness_max_path = str(p_max)

        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(res.summary_table())
        return 0 if res.verdict != "INFEASIBLE" else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
