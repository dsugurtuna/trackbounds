"""Extract per-cell centroids, fluorescence intensities, border distances, and lineage from CTC datasets."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trackbounds.graph import calibrate_from_tracks  # noqa: E402


def _extract_sequence(dataset_dir: Path, seq: str, out_csv: Path) -> pd.DataFrame:
    raw_dir = dataset_dir / seq
    tra_dir = dataset_dir / f"{seq}_GT" / "TRA"
    man_track_path = tra_dir / "man_track.txt"
    if not man_track_path.exists():
        raise FileNotFoundError(f"Missing {man_track_path}")

    mt = pd.read_csv(
        man_track_path,
        sep=r"\s+",
        header=None,
        names=["track_id", "t_start", "t_end", "parent_id"],
    )
    parent_map = dict(
        zip(mt["track_id"].to_numpy(dtype=np.int64), mt["parent_id"].to_numpy(dtype=np.int64))
    )

    tra_files = sorted(tra_dir.glob("man_track*.tif"))
    raw_files = {p.name: p for p in sorted(raw_dir.glob("t*.tif"))}
    if not tra_files:
        raise FileNotFoundError(f"No man_track*.tif files in {tra_dir}")

    rows: list[dict[str, float | int]] = []
    img_shape: tuple[int, int] | None = None

    for tra_path in tra_files:
        m = re.search(r"(\d+)\.tif$", tra_path.name)
        if not m:
            continue
        frame_str = m.group(1)
        t_idx = int(frame_str)
        raw_name = f"t{frame_str}.tif"
        if raw_name not in raw_files:
            raise FileNotFoundError(f"Missing raw image {raw_dir / raw_name}")

        mask = np.asarray(Image.open(tra_path))
        img = np.asarray(Image.open(raw_files[raw_name]), dtype=np.float64)
        if mask.shape != img.shape:
            raise ValueError(f"Shape mismatch at frame {t_idx}: {mask.shape} vs {img.shape}")
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask, got {mask.shape}")
        H, W = mask.shape
        img_shape = (H, W)

        # Frame-level background estimate (median of background pixels outside nuclei).
        bg_pix = img[mask == 0]
        bg_med = float(np.median(bg_pix)) if bg_pix.size > 0 else 0.0

        nz = mask > 0
        if not np.any(nz):
            continue
        ys_nz, xs_nz = np.nonzero(nz)
        lbls_nz = mask[ys_nz, xs_nz].astype(np.int64)
        vals_nz = img[ys_nz, xs_nz]

        order = np.argsort(lbls_nz, kind="mergesort")
        lbls_s = lbls_nz[order]
        ys_s = ys_nz[order].astype(np.float64)
        xs_s = xs_nz[order].astype(np.float64)
        vals_s = vals_nz[order]

        uniq_lbls, start_idx, counts = np.unique(
            lbls_s, return_index=True, return_counts=True
        )
        for tid_val, s_i, area in zip(uniq_lbls.tolist(), start_idx.tolist(), counts.tolist()):
            e_i = s_i + area
            yy = ys_s[s_i:e_i]
            xx = xs_s[s_i:e_i]
            vv = vals_s[s_i:e_i]
            cy = float(np.mean(yy))
            cx = float(np.mean(xx))
            centroid_bdist = float(min(cy, (H - 1) - cy, cx, (W - 1) - cx))
            mask_bdist = float(
                min(
                    float(yy.min()),
                    float((H - 1) - yy.max()),
                    float(xx.min()),
                    float((W - 1) - xx.max()),
                )
            )
            mean_int = float(np.mean(vv))
            p90_int = float(np.quantile(vv, 0.90))
            rows.append(
                {
                    "t": t_idx,
                    "track_id": int(tid_val),
                    "parent_track_id": int(parent_map.get(int(tid_val), 0)),
                    "y": cy,
                    "x": cx,
                    "area": int(area),
                    "mean_intensity": mean_int,
                    "mean_intensity_bgsub": mean_int - bg_med,
                    "p90_intensity": p90_int,
                    "p90_intensity_bgsub": p90_int - bg_med,
                    "total_intensity_bgsub": float(np.sum(vv - bg_med)),
                    "border_dist": centroid_bdist,
                    "mask_border_dist": mask_bdist,
                }
            )

    df = pd.DataFrame(rows).sort_values(["t", "track_id"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    assert img_shape is not None
    fov_bounds = (np.array([0.0, 0.0]), np.array([float(img_shape[0] - 1), float(img_shape[1] - 1)]))
    cal = calibrate_from_tracks(df, coord_cols=["y", "x"], fov_bounds=fov_bounds)
    per_frame = df.groupby("t").size()
    print(
        f"[{dataset_dir.name}/{seq}] shape={img_shape}, frames={df['t'].nunique()}, "
        f"dets={len(df)} (per_frame min/med/max={per_frame.min()}/{per_frame.median():.1f}/{per_frame.max()}), "
        f"tracks={cal['n_tracks']}, divs={cal['n_divisions']}, gaps={cal['n_gaps']}, "
        f"entries={cal['n_entries']} (bdist p95={cal['entry_border_dist']['p95']:.1f}, max={cal['entry_border_dist']['max']:.1f}), "
        f"exits={cal['n_exits']} (bdist p95={cal['exit_border_dist']['p95']:.1f}, max={cal['exit_border_dist']['max']:.1f})"
    )
    print(
        f"    speed mean/p95/max = {cal['step_speed']['mean']:.2f} / {cal['step_speed']['p95']:.2f} / {cal['step_speed']['max']:.2f} px/frame | "
        f"div_dist mean/max = {cal['div_dist']['mean']:.2f} / {cal['div_dist']['max']:.2f} px"
    )
    print(
        f"    mean_int_bgsub q25/q50/q75/q90 = {np.quantile(df['mean_intensity_bgsub'], [0.25, 0.5, 0.75, 0.90]).round(2)}"
    )
    return df


def main() -> None:
    ctc_root = ROOT / "data" / "ctc"
    specs = [
        ("Fluo-N2DH-GOWT1", "01", ctc_root / "gowt1_01.csv"),
        ("Fluo-N2DH-GOWT1", "02", ctc_root / "gowt1_02.csv"),
        ("Fluo-N2DL-HeLa", "01", ctc_root / "hela_01.csv"),
        ("Fluo-N2DL-HeLa", "02", ctc_root / "hela_02.csv"),
    ]
    for ds_name, seq, out_csv in specs:
        _extract_sequence(ctc_root / ds_name, seq, out_csv)


if __name__ == "__main__":
    main()
