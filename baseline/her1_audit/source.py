"""Read the four published Cell Systems supplements after verifying the exact bytes.
The cached copies stay in a local folder. No credentials or user data are used.
"""

import hashlib
import io
import importlib
import os
import pickle
import subprocess
import zipfile
import numpy as np
import pandas as pd

ROOT = "https://ars.els-cdn.com/content/image/1-s2.0-S2405471226001900-"
HASH = {
    "mmc3.zip": "526913536eb4d49baca00c30fbed4e09b46deb53e11b0d6a432a888bfa44b784",
    "mmc4.zip": "b7eac37e9aaa489a7757e7e15cd05b533a36a9287e329d613cb886a4fa0f920d",
    "mmc5.csv": "b55030354ce9ae5b977c68eabd9a2bea8c6927b08ee88418f2d1b8f4671b49eb",
    "mmc7.zip": "31549bef44dc380f013117735e06a2e5e57bb723239833f4bcbb473494f9ae5a",
}


def check_hash(path, expected):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Publisher file changed or is incomplete: {path}")


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in HASH.items():
        out = folder / name
        if not out.exists():
            tmp = folder / (name + ".part")
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "300",
                    "-o",
                    str(tmp),
                    ROOT + name,
                ],
                check=True,
            )
            check_hash(tmp, digest)
            os.replace(tmp, out)
        check_hash(out, digest)


class FrameReader(pickle.Unpickler):
    safe = {
        "pandas.core.frame.DataFrame",
        "pandas.core.internals.managers.BlockManager",
        "pandas._libs.internals._unpickle_block",
        "numpy.core.numeric._frombuffer",
        "numpy.dtype",
        "numpy.core.multiarray._reconstruct",
        "numpy.ndarray",
        "builtins.slice",
        "pandas.core.indexes.base._new_Index",
        "pandas.core.indexes.base.Index",
        "pandas.core.indexes.range.RangeIndex",
    }

    def find_class(self, mod, name):
        if mod + "." + name not in self.safe:
            raise ValueError((mod, name))
        if mod.startswith("numpy.core.") and int(np.__version__.split(".")[0]) >= 2:
            mod = mod.replace("numpy.core.", "numpy._core.")
        return getattr(importlib.import_module(mod), name)


def load_zip(folder, n):
    with zipfile.ZipFile(folder / f"mmc{n}.zip") as z:
        return FrameReader(io.BytesIO(z.read(f"cels_101708_mmc{n}.pkl"))).load()


def get(folder):
    download(folder)
    s, t, a = [load_zip(folder, i) for i in (3, 4, 7)]
    s = s.drop(columns=["data"])
    s.nucleus_id = s.nucleus_id.astype(int)
    chosen = set(s.nucleus_id.astype(int).unique())
    tr = pd.concat(
        [
            chunk[chunk.track_id.isin(chosen)]
            for chunk in pd.read_csv(folder / "mmc5.csv", chunksize=100000)
        ],
        ignore_index=True,
    )
    return s, t, a, tr


def build(folder):
    global s, tracks, axis, scans, ids, N, T, M, I, Y, si, sj
    s, scans, axis, tracks = get(folder)
    assert len(s) == 2279 and len(scans) == 179 and len(tracks) == 12203
    assert not s.duplicated(["nucleus_id", "t"]).any()
    assert not tracks.duplicated(["track_id", "t"]).any()
    ids = np.sort(s.nucleus_id.unique())
    N = len(ids)
    T = len(scans)
    M = np.zeros((N, T), bool)
    ri, ti = np.searchsorted(ids, tracks.track_id), tracks.t.values
    M[ri, ti] = 1
    si, sj = np.searchsorted(ids, s.nucleus_id), s.t.astype(int)
    I = np.zeros((N, T))
    I[si, sj] = s.gauss3d_dog
    Y = (I > 0).astype("int8")
    Y[~M] = -1
    assert N == 101 and (I > 0).sum() == 2253
    assert ((I > 0) & ~M).sum() == 22
    assert (Y == 1).sum() == 2231
    assert M.shape == (101, 179) and M.all(axis=1).sum() == 5


def cohorts(span=90):
    use = np.lib.stride_tricks.sliding_window_view(M, span, axis=1).all(-1)
    first = use.sum(0).argmax()
    return first, np.where(use[:, first])[0], np.arange(first, first + span)


def groups(rows, frame, k=4, use_scan=True):
    loc = (
        tracks.loc[tracks.t.eq(frame)]
        .set_index("track_id")
        .reindex(ids[rows])[["z", "y", "x"]]
        .to_numpy()
    )
    scale = np.array([1, 0.485, 0.485])
    path = (
        axis.loc[
            axis.t.eq(scans[frame] if use_scan else frame), ["z", "y", "x"]
        ].to_numpy(float)
        * scale
    )
    vec = np.diff(path, axis=0)
    d = np.linalg.norm(vec, axis=1)
    offs = loc[:, None, :] * scale - path[None, :-1, :]
    u = np.clip((vec * offs).sum(-1) / np.maximum(d * d, 1e-14), 0, 1)
    which = np.linalg.norm(offs - u[:, :, None] * vec, axis=2).argmin(-1)
    ref = np.r_[0, d.cumsum()][which] + d[which] * u[np.arange(len(loc)), which]
    observed = np.isfinite(loc).all(axis=1)
    splits = np.array_split(
        np.argsort(np.where(observed, ref, np.inf))[: observed.sum()], k
    )
    if not observed.all():
        splits.append(np.where(~observed)[0])
    return splits
