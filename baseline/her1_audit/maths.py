import numpy as np
from scipy.stats import beta


def B(p):
    return p[0] + np.maximum(0, np.diff(p)).sum()


def fitband(lo, hi):
    prev = 0
    tot = 0
    for l, h in zip(lo, hi):
        now = max(l, min(h, prev))
        if now > prev:
            tot += now - prev
        prev = now
    return tot


def sharp(lo, hi):
    # odd-length alternating subsequences. pick lower endpoints for +, upper for -
    a = np.full(len(lo) + 1, -np.inf)
    a[0] = 0.0
    for t, (l, u) in enumerate(zip(lo, hi)):
        a[1 : t + 2] = np.maximum(
            a[1 : t + 2], a[: t + 1] + np.where(np.arange(t + 1) % 2, -u, l)
        )
    b = max(0, a[1::2].max())
    r = max(0, ((a[3::2] - 1) / np.arange(1, len(a[1::2]))).max(initial=0))
    assert abs(b - fitband(lo, hi)) < 1e-7
    assert fitband(np.maximum(0, lo - r), np.minimum(1 - r, hi)) <= 1 - r + 1e-8
    return b, r


def conf(k, u, n, m):
    tail = 0.025 / m
    lo = beta.ppf(tail, np.maximum(1, k), n - k + 1)
    hi = beta.ppf(1 - tail, u + 1, np.maximum(1, n - u))
    return np.where(k == 0, 0, lo), np.where(u == n, 1, hi)
