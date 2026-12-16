"""Run this file from a clean folder. See README.md for estimands and assumptions."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import source as src
from maths import B, sharp, conf
from fast import required
from stats import perm, sim
from automaton import flow


def opt_witness(X, scans):
    # Maximize a signed alternating count at each odd-length subsequence.
    n, t = X.shape
    low = (X == 1).sum(0)
    high = n - (X == 0).sum(0)
    opt = [(0, ())] + [(-(10**9), ())] * t
    for i, (l, h) in enumerate(zip(low, high)):
        for j in range(i, -1, -1):
            score = opt[j][0] + (l if j % 2 == 0 else -h)
            if score > opt[j + 1][0]:
                opt[j + 1] = (score, opt[j][1] + (i,))
    candidates = [(k, (v - n) / k, ix) for k, (v, ix) in enumerate(opt[1::2]) if k]
    rows = []
    for typ, (k, score, s) in zip(
        ("best_three", "best_any"), [candidates[0], max(candidates, key=lambda x: x[1])]
    ):
        for j, i in enumerate(s):
            term = low[i] if j % 2 == 0 else -high[i]
            rows.append(
                dict(
                    selection=typ,
                    position=j + 1,
                    scan=int(scans[i]),
                    on=int(low[i]),
                    missing=int(high[i] - low[i]),
                    signed_count=int(term),
                    fractional_recurrent_count=max(0, score),
                )
            )
    return rows


def linked(x, gap):
    # Count an observed return only if a known silent block is bracketed by two positive observations.
    loc = np.flatnonzero(x == 1)
    if len(loc) < 2:
        return 0
    run = 0
    for v in x[loc[0] + 1 : loc[-1]]:
        run = run + 1 if v == 0 else 0
        if run >= gap:
            return 1
    return 0


def analyse(X, groups, check=True):
    records = []
    n = sum(map(len, groups))
    t = X.shape[1]
    for j, ix in enumerate(groups):
        z = X[ix]
        m = len(ix)
        # The anonymous calculation only sees these two marginal counts.
        low = (z == 1).sum(0)
        high = m - (z == 0).sum(0)
        avail = m - high + low
        raw = np.nan if avail.min() == 0 else B(low / avail)
        b, r = sharp(low / m, high / m)
        L, U = conf(low, high, m, len(groups) * t)
        bc, rc = sharp(L, U)
        assert rc < 1e-8 or bc > 1
        one = int(required(low, high, m, 1))
        three = int(required(low, high, m, 3))
        assert one == int(np.ceil(m * r - 1e-7))
        if check:
            f = flow(low, high, m, 1)
            assert abs(f - m * r) < 1e-6
            for gap, goal in [(1, one), (3, three)]:
                assert abs(flow(low, high, m, gap, True) - goal) < 1e-6
        # Only now score linked tracks.
        real1 = sum(linked(row, 1) for row in z)
        real3 = sum(linked(row, 3) for row in z)
        assert 0 <= one <= real1 and 0 <= three <= real3 and three <= one
        records.append(
            dict(
                n=m,
                B_plugin=raw,
                B_missing=b,
                B_band95=bc,
                r_lower95=rc,
                r_continuous=r,
                min_1=one,
                observed_1=real1,
                min_3=three,
                observed_3=real3,
            )
        )
    res = {
        k: (
            sum(row[k] for row in records)
            if k == "n" or k.startswith(("min_", "observed_"))
            else sum(row["n"] * row[k] for row in records) / n
        )
        for k in records[0]
    }
    for g in [1, 3]:
        res[f"recovery_{g}"] = res[f"min_{g}"] / max(res[f"observed_{g}"], 1)
    return res, records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument(
        "--quick",
        action="store_true",
        help="Only run primary counts and integer-program checks",
    )
    a = p.parse_args()
    src.build(a.data)
    a.out.mkdir(exist_ok=True, parents=True)
    all_results = []
    all_groups = []
    witnesses = []
    perms = []
    simulations = []
    ablations = []
    counts = []
    for panel in ["all101", "complete45"]:
        if panel == "all101":
            f = src.M.sum(0).argmax()
            rr = np.arange(src.N)
            cc = np.arange(src.T)
        else:
            f, rr, cc = src.cohorts(90)
            assert len(rr) == 45 and f == 8
        X = src.Y[np.ix_(rr, cc)]
        gr = src.groups(rr, f)
        for gap in (1, 3):
            # Recover an explicit compatible anonymous history at the integer optimum.
            need, full, masked = flow(
                (X == 1).sum(0), (X != 0).sum(0), len(X), gap, True, True
            )
            for value in (-1, 0, 1):
                assert np.array_equal((X == value).sum(0), (masked == value).sum(0))
            for z0 in (full, masked):
                assert sum(linked(row, gap) for row in z0) == need
            assert need == int(required((X == 1).sum(0), (X != 0).sum(0), len(X), gap))
            if gap == 3:
                for typ, rows in [("partial", masked), ("complete", full)]:
                    pd.DataFrame(
                        rows, columns=[f"scan_{j}" for j in src.scans[cc]]
                    ).to_csv(a.out / f"constructed_{panel}_{typ}.csv", index=False)
        all_g = [np.arange(len(X))]
        versions = {"pooled": all_g, "AP_fixed": gr}
        if panel == "all101":
            versions.update(
                {"ref98_pooled": [np.concatenate(gr[:4])], "ref98_AP": gr[:4]}
            )
        for scheme, gs in versions.items():
            z, rows = analyse(X, gs)
            all_results.append(
                dict(
                    panel=panel,
                    scheme=scheme,
                    frames=len(cc),
                    reference_scan=src.scans[f],
                    **z,
                )
            )
            for gi, row in enumerate(rows):
                all_groups.append(dict(panel=panel, scheme=scheme, group=gi + 1, **row))
        for gi, idx in enumerate(all_g + gr):
            x = X[idx]
            for t0, scan in enumerate(src.scans[cc]):
                counts.append(
                    dict(
                        panel=panel,
                        group=gi,
                        scan=scan,
                        slots=len(x),
                        on=(x[:, t0] == 1).sum(),
                        off=(x[:, t0] == 0).sum(),
                        unknown=(x[:, t0] < 0).sum(),
                    )
                )
        witnesses.extend(dict(panel=panel, **w) for w in opt_witness(X, src.scans[cc]))
        if a.quick:
            continue
        for gap, matched in [(1, False), (3, False)] + (
            [(1, True), (3, True)] if panel == "all101" else []
        ):
            observed, mean, q, hits, pval = perm(X, gr, gap=gap, blocked=matched)
            perms.append(
                dict(
                    panel=panel,
                    matched=matched,
                    gap=gap,
                    measured=observed,
                    null_mean=mean,
                    null025=q[0],
                    null50=q[1],
                    null975=q[2],
                    n_at_least=hits,
                    permutations=10000,
                    p_plus_one=pval,
                )
            )
        anyspot = src.Y.copy()
        anyspot[src.si, src.sj] = 1
        with_orphans = src.Y.copy()
        with_orphans[src.I > 0] = 1
        bracketed = X.copy()
        for row in bracketed:
            hits = np.flatnonzero(row == 1)
            if len(hits):
                row[: hits[0]] = -1
                row[hits[-1] + 1 :] = -1
            else:
                row[:] = -1
        extras = [
            ("only_between_first_and_last_positive", bracketed, gr),
            ("include_22_untracked_positives", with_orphans[np.ix_(rr, cc)], gr),
            ("all_curated_spots_including_zero", anyspot[np.ix_(rr, cc)], gr),
            ("axis_by_compressed_frame", X, src.groups(rr, f, use_scan=False)),
        ]
        if panel == "complete45":
            for phase in range(3):
                extras.append((f"every_third_frame_start_{phase}", X[:, phase::3], gr))
        for nm, xx, gg in extras:
            for label, groups in [("pooled", all_g), ("AP_fixed", gg)]:
                z, _ = analyse(xx, groups, check=False)
                ablations.append(dict(panel=panel, change=nm, scheme=label, **z))
        if panel == "complete45":
            simulations.append(
                dict(
                    design="fixed_p_half_100_times",
                    **sim(np.full((1, 100), 0.5), [1], [100]),
                )
            )
            simulations.append(
                dict(
                    design="pooled45_empirical_90_times",
                    **sim(X.mean(0)[None, :], [1], [100]),
                )
            )
            simulations.append(
                dict(
                    design="fixed_AP45_empirical_90_times",
                    **sim(
                        np.array([X[g].mean(0) for g in gr]),
                        np.array([len(g) for g in gr]) / len(X),
                        [27, 25, 24, 24],
                    ),
                )
            )
    for file, rows in [
        ("results", all_results),
        ("groups", all_groups),
        ("witnesses", witnesses),
        ("permutations", perms),
        ("resampling", simulations),
        ("sensitivity", ablations),
        ("marginal_counts", counts),
    ]:
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.to_csv(a.out / (file + ".csv"), index=False, float_format="%.8f")
        if file in ["results", "permutations", "resampling"]:
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
