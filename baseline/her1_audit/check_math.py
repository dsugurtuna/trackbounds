import numpy as np
from fast import min_entries, required
from automaton import flow

gen = np.random.default_rng(100289)
for i in range(1000):
    n = int(gen.integers(1, 35))
    t = int(gen.integers(4, 80))
    g = int(gen.integers(1, min(7, t)))
    k = gen.integers(0, n + 1, t)
    u = k + np.floor(gen.random(t) * (n - k) * (i % 5) / 4).astype(int)
    x = flow(k, u, n, gap=g, integer=(i % 3 == 0))
    r = required(k, u, n, g)
    if abs(np.ceil(x - 1e-7) - r) > 0.0001:
        raise AssertionError((i, n, t, g, k, u, x, r))
    if i % 3:
        w = min_entries(np.maximum(0, k - x), np.minimum(n - x, u), g)
        if w > n - x + 1e-6 or (
            x > 1e-5
            and min_entries(np.maximum(0, k - x + 1e-5), np.minimum(n - x + 1e-5, u), g)
            <= n - x + 1e-5 + 1e-8
        ):
            raise AssertionError((i, n, t, g, k, u, x, r, w))
else:
    print("PASS", i + 1)
