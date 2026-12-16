import numpy as np


def min_entries(l, u, g):
    # Earliest-deadline-first scheduling of histories between events.
    # a counts records that have already started, d counts retired records.
    # To avoid re-entry, every still eligible old record needs to have been
    # active at least once in the last g frames. ss is that rolling capacity.
    ss = np.cumsum(u, axis=-1)
    ss[..., g:] -= ss[..., :-g].copy()
    a = np.zeros_like(l[..., 0])
    d = a.copy()
    for t in range(l.shape[-1]):
        a = np.maximum(a, d + l[..., t])
        d = np.maximum(d, a - ss[..., t])
    return a


def required(l, u, n, g):
    # Exempt m records from the no-return rule. Each can contribute at most
    # one positive at each frame. Binary search the smallest feasible m.
    above = np.broadcast_to(np.asarray(n, dtype=np.int32), l.shape[:-1]).copy()
    below = np.full_like(above, -1)
    for _ in range(int(np.max(n)).bit_length() + 1):
        m = np.maximum(0, (above + below) // 2)
        b = min_entries(
            np.maximum(0, l - m[..., None]), np.minimum((n - m)[..., None], u), g
        )
        ok = b <= n - m
        above = np.where(ok, m, above)
        below = np.where(ok, below, m)
    return above
