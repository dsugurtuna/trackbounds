"""Small state-flow linear program. State 0 = never positive, 1 = positive now,
2 .. gap = short silence, gap+1 = long silence. Extra mass free to do anything."""

import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix


def flow(lo, hi, n, gap=3, integer=False, construct=False):
    # Conservation, known marginal intervals, and unrestricted paths paid once each
    # Equivalent to minimizing the mass of paths exhibiting 1 0{gap,} 1.
    T = len(lo)
    E = [(0, 0, 0), (0, 1, 1)]
    for a in range(1, gap + 1):
        E.extend([(a, a + 1, 0), (a, 1, 1)])
    E.append((gap + 1, gap + 1, 0))
    J = len(E) * T + 1
    nstate = gap + 2
    data = []
    ii = []
    jj = []
    lower = []
    upper = []

    def row(pairs, L, U):
        k = len(lower)
        for col, v in pairs:
            ii.append(k)
            jj.append(col)
            data.append(v)
        lower.append(L)
        upper.append(U)

    for t in range(T):
        for a in range(nstate):
            pairs = [(1 + t * len(E) + j, 1) for j, x in enumerate(E) if x[0] == a]
            if t:
                pairs.extend(
                    (1 + (t - 1) * len(E) + j, -1) for j, x in enumerate(E) if x[1] == a
                )
            if t == 0 and a == 0:
                pairs.append((0, 1))
            z = n if t == 0 and a == 0 else 0
            row(pairs, z, z)
        k = [(1 + t * len(E) + j, 1) for j, x in enumerate(E) if x[2] == 1]
        row(k + [(0, 1)], lo[t], np.inf)
        row(k, 0, hi[t])
    mat = coo_matrix((data, (ii, jj)), shape=(len(lower), J)).tocsr()
    c = np.zeros(J)
    c[0] = 1
    res = milp(
        c,
        integrality=int(integer),
        bounds=Bounds(0, n),
        constraints=LinearConstraint(mat, lower, upper),
        options={"mip_rel_gap": 0},
    )
    assert res.success, res.message
    if construct:
        assert integer
        r = int(round(res.x[0]))
        counts = np.rint(res.x[1:]).astype(int).reshape(T, len(E))
        paths = np.zeros((n, T), dtype=int)
        states = np.zeros(n - r, dtype=int)
        for t in range(T):
            after = np.full(n - r, -1, dtype=int)
            for j, (a, b, sym) in enumerate(E):
                w = counts[t, j]
                who = np.flatnonzero((states == a) & (after == -1))[:w]
                assert len(who) == w
                paths[who, t] = sym
                after[who] = b
            assert not np.any(after < 0)
            states = after
            # The last r rows are unrestricted. Supply whatever positive mass
            # is still needed after routing all non-recurrent records.
            need = max(0, int(lo[t] - paths[:, t].sum()))
            assert need <= r
            if need:
                paths[n - r : n - r + need, t] = 1
        assert np.all((paths.sum(0) >= lo) & (paths.sum(0) <= hi))
        shown = paths.copy()
        for t in range(T):
            for val, w in [(1, int(lo[t])), (0, int(n - hi[t]))]:
                keep = np.flatnonzero(paths[:, t] == val)
                shown[keep[w:], t] = -1
        return r, paths, shown
    return res.fun
