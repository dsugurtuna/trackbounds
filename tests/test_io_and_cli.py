"""Tests for LapTrack, Ultrack, CTC adapters, stride timestamps, and trackbounds CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from laptrack import LapTrack
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLI_CMD = [sys.executable, "-m", "trackbounds.cli"]
sys.path.insert(0, str(ROOT / "src"))

from trackbounds.audit import audit_tracks  # noqa: E402
from trackbounds.automata import count_lineage_events, reactivation_automaton  # noqa: E402
from trackbounds.graph import build_open_velocity_graph  # noqa: E402
from trackbounds.io import laptrack_to_dataframe, load_tracks  # noqa: E402


def _make_dividing_laptrack_fixture(tmp_path: Path) -> tuple[Path, Path]:
    # Frame 0: one mother cell at (50, 50) sig=1; one bystander cell at (50, 55) sig=0
    # Frame 1: mother divides into (48, 50) sig=0 and (52, 50) sig=0; bystander moves to (50, 55.5) sig=0
    # Frame 2..4: daughters move smoothly while bystander stays at 0; one daughter reactivates sig=1 at t=4
    rows = [
        {"frame": 0, "centroid-0": 50.0, "centroid-1": 50.0, "signal": 1},
        {"frame": 0, "centroid-0": 50.0, "centroid-1": 55.0, "signal": 0},
        {"frame": 1, "centroid-0": 48.0, "centroid-1": 50.0, "signal": 0},
        {"frame": 1, "centroid-0": 52.0, "centroid-1": 50.0, "signal": 0},
        {"frame": 1, "centroid-0": 50.0, "centroid-1": 55.5, "signal": 0},
        {"frame": 2, "centroid-0": 47.0, "centroid-1": 50.0, "signal": 0},
        {"frame": 2, "centroid-0": 53.0, "centroid-1": 50.0, "signal": 0},
        {"frame": 2, "centroid-0": 50.0, "centroid-1": 56.0, "signal": 0},
        {"frame": 3, "centroid-0": 46.5, "centroid-1": 50.0, "signal": 0},
        {"frame": 3, "centroid-0": 53.5, "centroid-1": 50.0, "signal": 1},
        {"frame": 3, "centroid-0": 50.0, "centroid-1": 56.5, "signal": 0},
    ]
    det_df = pd.DataFrame(rows)
    lt = LapTrack(
        cutoff=4.0**2,
        splitting_cutoff=4.0**2,
        gap_closing_cutoff=False,
    )
    track_df, split_df, _ = lt.predict_dataframe(
        det_df, coordinate_cols=["centroid-0", "centroid-1"], only_coordinate_cols=False
    )
    track_csv = tmp_path / "laptrack_tracks.csv"
    split_csv = tmp_path / "laptrack_splits.csv"
    track_df.to_csv(track_csv, index=False)
    split_df.to_csv(split_csv, index=False)

    # Also test programmatic helper.
    comb = laptrack_to_dataframe(track_df, split_df)
    assert "parent_track_id" in comb.columns
    assert int((comb["parent_track_id"] >= 0).sum()) >= 2
    return track_csv, split_csv


def test_laptrack_adapter_and_cli_witness(tmp_path: Path):
    track_csv, split_csv = _make_dividing_laptrack_fixture(tmp_path)
    loaded = load_tracks(track_csv, fmt="laptrack", split_csv=split_csv, signal_col="signal")
    assert loaded["format"] == "laptrack"
    assert loaded["coord_cols"] == ["centroid-0", "centroid-1"]
    assert int((loaded["df"]["parent_track_id"] >= 0).sum()) >= 2

    wdir = tmp_path / "witnesses"
    cmd = [
        *CLI_CMD,
        "audit",
        str(track_csv),
        "--format",
        "laptrack",
        "--split-csv",
        str(split_csv),
        "--signal-col",
        "signal",
        "--query",
        "reactivation",
        "--gap",
        "2",
        "--v-max",
        "2.5",
        "--r-div",
        "3.5",
        "--allow-divisions",
        "--witness-dir",
        str(wdir),
        "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    assert payload["lower_bound"] is not None and payload["upper_bound"] is not None
    assert payload["lower_bound"] <= payload["reported_events"] <= payload["upper_bound"]
    assert payload["exact_integer"] is True

    wmin_path = wdir / "witness_min.csv"
    wmax_path = wdir / "witness_max.csv"
    assert wmin_path.exists() and wmax_path.exists()
    wmin_loaded = load_tracks(wmin_path, fmt="generic", coord_cols=["centroid-0", "centroid-1"], signal_col="signal")
    aut = reactivation_automaton(gap=2)
    assert count_lineage_events(wmin_loaded["df"], aut)["events"] == payload["lower_bound"]


def test_ultrack_and_ctc_adapters_and_cli(tmp_path: Path):
    # 1. Ultrack format with continuous fluorescence + --threshold
    udf = pd.DataFrame(
        [
            {"track_id": 10, "parent_track_id": -1, "t": 0, "y": 10.0, "x": 10.0, "mean_intensity": 25.0},
            {"track_id": 10, "parent_track_id": -1, "t": 1, "y": 10.5, "x": 10.0, "mean_intensity": 5.0},
            {"track_id": 10, "parent_track_id": -1, "t": 2, "y": 11.0, "x": 10.0, "mean_intensity": 4.0},
            {"track_id": 10, "parent_track_id": -1, "t": 3, "y": 11.5, "x": 10.0, "mean_intensity": 30.0},
            {"track_id": 11, "parent_track_id": -1, "t": 0, "y": 50.0, "x": 50.0, "mean_intensity": 3.0},
            {"track_id": 11, "parent_track_id": -1, "t": 1, "y": 50.2, "x": 50.0, "mean_intensity": 2.0},
            {"track_id": 11, "parent_track_id": -1, "t": 2, "y": 50.4, "x": 50.0, "mean_intensity": 2.0},
            {"track_id": 11, "parent_track_id": -1, "t": 3, "y": 50.6, "x": 50.0, "mean_intensity": 2.0},
        ]
    )
    u_csv = tmp_path / "ultrack.csv"
    udf.to_csv(u_csv, index=False)
    cmd = [
        *CLI_CMD,
        "audit",
        str(u_csv),
        "--format",
        "ultrack",
        "--signal-col",
        "mean_intensity",
        "--threshold",
        "15.0",
        "--query",
        "reactivation",
        "--gap",
        "2",
        "--v-max",
        "2.0",
        "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout)
    assert res["reported_events"] == 1
    assert res["lower_bound"] == 1 and res["upper_bound"] == 1
    assert res["verdict"] == "CERTIFIED_TIGHT"

    # 2. CTC man_track.txt join (track_id >= 1, parent_id = 0 root)
    ctc_csv = tmp_path / "ctc_det.csv"
    man_track = tmp_path / "man_track.txt"
    cdf = pd.DataFrame(
        [
            {"track_id": 1, "t": 0, "y": 5.0, "x": 5.0, "signal": 1},
            {"track_id": 1, "t": 1, "y": 5.2, "x": 5.2, "signal": 0},
            {"track_id": 2, "t": 2, "y": 4.8, "x": 5.1, "signal": 1},
            {"track_id": 3, "t": 2, "y": 6.0, "x": 5.4, "signal": 0},
        ]
    )
    cdf.to_csv(ctc_csv, index=False)
    man_track.write_text("1 0 1 0\n2 2 2 1\n3 2 2 1\n")
    loaded_ctc = load_tracks(ctc_csv, fmt="ctc", split_csv=man_track, signal_col="signal")
    assert set(loaded_ctc["df"]["parent_track_id"].tolist()) == {0, 1}
    aut_g1 = reactivation_automaton(gap=1)
    assert audit_tracks(
        loaded_ctc["df"],
        coord_cols=["y", "x"],
        automaton=aut_g1,
        v_max=2.0,
        r_div=2.0,
        allow_divisions=True,
        division_inheritance="inherit",
    ).reported_events == 1


def test_strided_timestamps_preserve_physical_dt():
    # Two cells moving at speed 1.0/frame, sampled at frames t = 0, 3, 6 (dt = 3).
    df = pd.DataFrame(
        [
            {"t": 0, "x": 0.0, "y": 0.0, "signal": 1},
            {"t": 0, "x": 10.0, "y": 0.0, "signal": 0},
            {"t": 3, "x": 3.0, "y": 0.0, "signal": 0},
            {"t": 3, "x": 13.0, "y": 0.0, "signal": 0},
            {"t": 6, "x": 6.0, "y": 0.0, "signal": 1},
            {"t": 6, "x": 16.0, "y": 0.0, "signal": 0},
        ]
    )
    # With v_max=1.1 and dt=3 -> radius=3.3 -> true move displacement 3.0 is feasible!
    g_ok, _ = build_open_velocity_graph(df, coord_cols=["x", "y"], signal_col="signal", v_max=1.1)
    assert len(g_ok.move_edges[(0, 1)][0]) == 2
    # Cost stored should be speed = 3.0 / 3.0 = 1.0 (not displacement 3.0)!
    assert np.allclose(g_ok.move_edges[(0, 1)][1], 1.0)
