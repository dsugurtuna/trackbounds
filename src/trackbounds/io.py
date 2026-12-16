"""Input/output adapters for LapTrack, Ultrack, Cell Tracking Challenge, and generic CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


def _detect_format(df: pd.DataFrame, fmt: str, split_csv: Path | str | None) -> str:
    if fmt != "auto":
        if fmt not in ("laptrack", "ultrack", "ctc", "generic"):
            raise ValueError(
                f"Unknown format {fmt!r}; expected auto, laptrack, ultrack, ctc, or generic"
            )
        return fmt
    cols = set(df.columns)
    if split_csv is not None:
        sp = Path(split_csv)
        if sp.name.endswith(".txt") and "man_track" in sp.name:
            return "ctc"
        return "laptrack"
    if "centroid-0" in cols or ("frame" in cols and "tree_id" in cols):
        return "laptrack"
    if {"track_id", "t", "y", "x"}.issubset(cols):
        return "ultrack"
    return "generic"


def _infer_frame_col(df: pd.DataFrame, fmt: str, frame_col: str | None) -> str:
    if frame_col is not None:
        if frame_col not in df.columns:
            raise ValueError(f"Frame column {frame_col!r} not in columns {list(df.columns)}")
        return frame_col
    candidates = (
        ["frame", "frame_idx", "t", "time", "frame_y"]
        if fmt == "laptrack"
        else ["t", "frame", "frame_idx", "time"]
    )
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not infer frame column from {list(df.columns)}")


def _infer_coord_cols(df: pd.DataFrame, fmt: str, coord_cols: Sequence[str] | None) -> list[str]:
    if coord_cols is not None:
        cols = list(coord_cols)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing coordinate columns {missing}")
        return cols
    cols = set(df.columns)
    presets = [
        ["centroid-0", "centroid-1", "centroid-2"],
        ["centroid-0", "centroid-1"],
        ["sz", "sy", "sx"],
        ["z", "y", "x"],
        ["sy", "sx"],
        ["y", "x"],
        ["x"],
    ]
    for p in presets:
        if all(c in cols for c in p):
            return p
    raise ValueError(f"Could not infer coordinate columns from {list(df.columns)}; pass coord_cols")


def _infer_signal_col(df: pd.DataFrame, signal_col: str | None) -> str:
    if signal_col is not None:
        if signal_col not in df.columns:
            raise ValueError(f"Signal column {signal_col!r} not in columns {list(df.columns)}")
        return signal_col
    for cand in (
        "signal",
        "state",
        "her1",
        "on",
        "binary",
        "label_signal",
        "mean_intensity",
        "intensity",
        "fluorescence",
    ):
        if cand in df.columns:
            return cand
    raise ValueError(f"Could not infer signal column from {list(df.columns)}; pass signal_col")


def laptrack_to_dataframe(
    track_df: pd.DataFrame,
    split_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Combine LapTrack's track_df and split_df into a standard DataFrame with parent_track_id."""
    out = track_df.reset_index(drop=False) if "frame" not in track_df.columns else track_df.copy()
    if "index" in out.columns and "frame" in out.columns:
        out = out.drop(columns=["index"])
    parent_map: dict[int, int] = {}
    if split_df is not None and len(split_df) > 0:
        if {"parent_track_id", "child_track_id"}.issubset(split_df.columns):
            for p, c in zip(
                split_df["parent_track_id"].to_numpy(dtype=np.int64),
                split_df["child_track_id"].to_numpy(dtype=np.int64),
            ):
                parent_map[int(c)] = int(p)
        else:
            raise ValueError(f"Unexpected LapTrack split_df columns: {list(split_df.columns)}")
    out["parent_track_id"] = [
        parent_map.get(int(tid), -1) for tid in out["track_id"].to_numpy(dtype=np.int64)
    ]
    return out


def _read_table(path: Path | str) -> pd.DataFrame:
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".parquet", ".pq"):
        return pd.read_parquet(p)
    if suf in (".tsv", ".txt"):
        return pd.read_csv(p, sep=None, engine="python")
    return pd.read_csv(p)


def load_tracks(
    path: Path | str | pd.DataFrame,
    fmt: str = "auto",
    split_csv: Path | str | pd.DataFrame | None = None,
    coord_cols: Sequence[str] | None = None,
    signal_col: str | None = None,
    threshold: float | None = None,
    invert_threshold: bool = False,
    frame_col: str | None = None,
    track_col: str | None = None,
    parent_col: str | None = None,
    require_signal: bool = True,
) -> dict[str, Any]:
    """Load tracking CSV/DataFrame across LapTrack, Ultrack, CTC, or generic formats."""
    df_raw = path.copy() if isinstance(path, pd.DataFrame) else _read_table(path)
    if len(df_raw) == 0:
        raise ValueError("Input tracking table is empty")

    detected_fmt = _detect_format(
        df_raw, fmt, None if isinstance(split_csv, pd.DataFrame) else split_csv
    )
    f_col = _infer_frame_col(df_raw, detected_fmt, frame_col)
    c_cols = _infer_coord_cols(df_raw, detected_fmt, coord_cols)
    s_col: str | None = None
    if require_signal:
        s_col = _infer_signal_col(df_raw, signal_col)
    elif signal_col is not None and signal_col in df_raw.columns:
        s_col = signal_col

    out = df_raw.copy()

    # Handle LapTrack split_csv or CTC man_track.txt joins.
    if detected_fmt == "laptrack" and split_csv is not None:
        sdf = split_csv.copy() if isinstance(split_csv, pd.DataFrame) else _read_table(split_csv)
        if len(sdf) > 0:
            if not {"parent_track_id", "child_track_id"}.issubset(sdf.columns):
                raise ValueError(
                    f"LapTrack split_csv must contain parent_track_id and child_track_id, got {list(sdf.columns)}"
                )
            pmap = dict(
                zip(
                    sdf["child_track_id"].to_numpy(dtype=np.int64),
                    sdf["parent_track_id"].to_numpy(dtype=np.int64),
                )
            )
            tcol = track_col or ("track_id" if "track_id" in out.columns else None)
            if tcol is None:
                raise ValueError("track_id column required when joining split_csv")
            out["parent_track_id"] = [
                pmap.get(int(t), -1) for t in out[tcol].to_numpy(dtype=np.int64)
            ]
    elif detected_fmt == "ctc" and split_csv is not None:
        mt_df = (
            split_csv.copy()
            if isinstance(split_csv, pd.DataFrame)
            else pd.read_csv(
                split_csv,
                sep=r"\s+",
                header=None,
                names=["track_id", "t_start", "t_end", "parent_id"],
            )
        )
        pmap = dict(
            zip(
                mt_df["track_id"].to_numpy(dtype=np.int64),
                mt_df["parent_id"].to_numpy(dtype=np.int64),
            )
        )
        tcol = track_col or "track_id"
        out["parent_track_id"] = [
            pmap.get(int(t), 0) for t in out[tcol].to_numpy(dtype=np.int64)
        ]

    # Normalize standard columns: t, track_id, parent_track_id, signal.
    if f_col != "t":
        out["t"] = out[f_col]
    out["t"] = out["t"].to_numpy(dtype=np.int64)

    t_col = track_col
    if t_col is None:
        t_col = "track_id" if "track_id" in out.columns else None
    has_tracks = t_col is not None
    if has_tracks:
        assert t_col is not None
        if t_col != "track_id":
            out["track_id"] = out[t_col]
        if not np.issubdtype(out["track_id"].dtype, np.integer):
            uniq_lbls = pd.Index(out["track_id"].unique())
            lbl_map = {v: i + 1 for i, v in enumerate(uniq_lbls.tolist())}
            out["track_id"] = out["track_id"].map(lbl_map).astype(np.int64)
            p_cand = parent_col or (
                "parent_track_id"
                if "parent_track_id" in out.columns
                else ("parent_id" if "parent_id" in out.columns else None)
            )
            if p_cand is not None:
                out["parent_track_id"] = [
                    lbl_map.get(v, -1) for v in out[p_cand].tolist()
                ]
        else:
            out["track_id"] = out["track_id"].to_numpy(dtype=np.int64)
            p_cand = parent_col or (
                "parent_track_id"
                if "parent_track_id" in out.columns
                else ("parent_id" if "parent_id" in out.columns else None)
            )
            if p_cand is not None:
                pvals = out[p_cand].fillna(-1).to_numpy(dtype=np.int64)
                out["parent_track_id"] = pvals
            else:
                out["parent_track_id"] = np.full(len(out), -1, dtype=np.int64)
    else:
        out["parent_track_id"] = np.full(len(out), -1, dtype=np.int64)

    # Signal binarization or validation.
    if s_col is not None:
        raw_sig = out[s_col].to_numpy()
        if np.any(pd.isna(raw_sig)):
            raise ValueError(f"Signal column {s_col!r} contains NaN values")
        if threshold is not None:
            f_sig = raw_sig.astype(np.float64)
            bin_sig = (f_sig <= float(threshold)) if invert_threshold else (f_sig >= float(threshold))
            out["signal"] = bin_sig.astype(np.int32)
        else:
            int_sig = raw_sig.astype(np.int64)
            if not np.allclose(raw_sig.astype(np.float64), int_sig.astype(np.float64)):
                raise ValueError(
                    f"Signal column {s_col!r} is non-integer float; provide --threshold to discretize"
                )
            if np.any(int_sig < 0):
                raise ValueError(f"Signal column {s_col!r} contains negative values (< 0)")
            out["signal"] = int_sig.astype(np.int32)

    return {
        "df": out,
        "format": detected_fmt,
        "frame_col": "t",
        "coord_cols": c_cols,
        "signal_col": "signal" if s_col is not None else None,
        "raw_signal_col": s_col,
        "has_tracks": has_tracks,
    }


def save_witness_csv(
    witness_df: pd.DataFrame,
    indexed_df: pd.DataFrame,
    coord_cols: Sequence[str],
    out_path: Path | str,
    orig_frame_col: str = "t",
) -> Path:
    """Merge witness trajectories with original frame & coordinate metadata and write CSV."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    extra_cols = [c for c in coord_cols if c not in ("t", "det_idx", "orig_frame")]
    if orig_frame_col in indexed_df.columns:
        meta_cols = ["_t_idx", "det_idx", orig_frame_col] + extra_cols
        meta = indexed_df[meta_cols].rename(
            columns={orig_frame_col: "orig_frame", "_t_idx": "t"}
        )
    else:
        meta_cols = ["_t_idx", "det_idx"] + extra_cols
        meta = indexed_df[meta_cols].rename(columns={"_t_idx": "t"})
        meta["orig_frame"] = meta["t"]
    merged = witness_df.merge(meta, on=["t", "det_idx"], how="left")
    ordered_cols = (
        ["t", "orig_frame", "det_idx", "track_id", "parent_track_id", "signal"]
        + [c for c in coord_cols if c not in ("t", "det_idx", "orig_frame", "track_id", "parent_track_id", "signal")]
    )
    merged = merged[ordered_cols].sort_values(["track_id", "t"], kind="mergesort")
    merged.to_csv(p, index=False)
    return p
