from fast import required
import numpy as np
from maths import conf


def min_b_many(lo, hi):
    # One scalar clamp per frame for all panels at once.
    z = np.zeros(lo.shape[:-1], dtype=lo.dtype)
    out = z.copy()
    for l, u in zip(np.moveaxis(lo, -1, 0), np.moveaxis(hi, -1, 0)):
        new = np.minimum(np.maximum(z, l), u)
        out += np.maximum(new - z, 0)
        z = new
    return out


def perm(X, groups, repeats=10000, seed=16122026, gap=1, blocked=False):
    rng = np.random.default_rng(seed)
    # leave the tiny group without a spatial coordinate in place
    G = 4
    sizes = np.array([len(a) for a in groups])
    order = np.concatenate(groups)
    cnt = sizes[:G].sum()
    plus = (X == 1).astype(np.int16)
    poss = (X != 0).astype(np.int16)

    def once(ind):
        starts = np.r_[0, sizes.cumsum()[:-1]]
        k = np.add.reduceat(plus[ind], starts, axis=1)
        u = np.add.reduceat(poss[ind], starts, axis=1)
        return required(k, u, sizes, gap).sum(axis=1)

    observed = once(order[None])[0]
    # For nonuniform track lengths compare only within entry and exit blocks.
    first = (X >= 0).argmax(1)
    last = X.shape[1] - 1 - (X[:, ::-1] >= 0).argmax(1)
    labels = (first // 30) * 1000 + (last // 30)
    blocks = (
        [
            np.flatnonzero(labels[order[:cnt]] == j)
            for j in np.unique(labels[order[:cnt]])
        ]
        if blocked
        else [np.arange(cnt)]
    )
    vals = []
    for start in range(0, repeats, 400):
        mat = np.tile(order, (min(400, repeats - start), 1))
        for b in blocks:
            mat[:, b] = rng.permuted(mat[:, b], axis=1)
        vals.extend(once(mat))
    vals = np.array(vals)
    return (
        int(observed),
        float(vals.mean()),
        [float(x) for x in np.quantile(vals, [0.025, 0.5, 0.975])],
        int((vals >= observed).sum()),
        (1 + (vals >= observed).sum()) / (1 + repeats),
    )


def best_sequences(p, km):
    # max signed sum with j terms ending in a positive coefficient, after each prefix
    n, g, T = p.shape
    cur = np.zeros((n, g, T))
    best = np.zeros((n, g, km))
    for j in range(2 * km + 1):
        if j == 0:
            cur = np.maximum.accumulate(p, axis=-1)
        else:
            cur = np.maximum.accumulate(
                cur[:, :, :-1] + ((-1) ** j) * p[:, :, j:], axis=-1
            )
        if j >= 2 and j % 2 == 0:
            best[:, :, j // 2 - 1] = cur[:, :, -1]
    return best


def sim(probs, weights, ng, reps=2000, seed=42202, alpha=0.05):
    # Conditional on a fixed empirical population. Fresh independent binomial draws by frame and group.
    rng = np.random.default_rng(seed)
    G, T = probs.shape
    weights = np.array(weights)
    ng = np.array(ng)
    ntrain = ng // 2
    nval = ng - ntrain

    def fake(n):
        return rng.binomial(n[:, None], probs, size=(reps, G, T))

    train = fake(ntrain)
    val = fake(nval)
    obs = train + val
    low = np.zeros_like(obs, dtype=float)
    high = low.copy()
    for i, n in enumerate(ng):
        lower, upper = conf(np.arange(n + 1), np.arange(n + 1), n, G * T)
        low[:, i, :] = lower[obs[:, i, :]]
        high[:, i, :] = upper[obs[:, i, :]]
    b0 = np.sum(min_b_many(obs, obs) / ng * weights, axis=1)
    bc = np.sum(min_b_many(low, high) * weights, axis=1)
    certified = (min_b_many(low, high) > 1 + 1e-10).any(axis=1)
    km = min(8, (T - 1) // 2)
    k = np.arange(1, km + 1)
    H = np.sqrt(0.5 * (2 * k + 1) * np.sum(weights**2 / nval) * np.log(1 / alpha))
    p = train / ntrain[:, None]
    a = best_sequences(p, km)
    objective = (np.sum(a * weights[None, :, None], axis=1) - 1 - H) / k
    chosen = np.argmax(objective, axis=1)
    test = np.zeros(reps)
    for sel in np.unique(chosen):
        ix = np.where(chosen == sel)[0]
        for gi in range(G):
            pred = p[ix, gi, :]
            measured = val[ix, gi, :] / nval[gi]
            last0 = np.zeros_like(pred)
            last1 = np.zeros_like(pred)
            # carry the validation score of the chosen training sequence; earliest optimum breaks ties
            for j in range(2 * sel + 3):
                sign = (-1) ** j
                v0 = last0[:, : T - j] + sign * pred[:, j:]
                v1 = last1[:, : T - j] + sign * measured[:, j:]
                last0 = np.maximum.accumulate(v0, axis=1)
                idx = np.where(
                    np.c_[np.ones(len(ix), bool), v0[:, 1:] > last0[:, :-1]],
                    np.arange(T - j),
                    0,
                )
                last1 = np.take_along_axis(
                    v1, np.maximum.accumulate(idx, axis=1), axis=1
                )
            assert np.allclose(last0[:, -1], a[ix, gi, sel])
            test[ix] += weights[gi] * last1[:, -1]
    rlow = np.maximum(0, (test - 1 - H[chosen]) / k[chosen])
    return dict(
        raw_mean=b0.mean(),
        raw_over=(b0 > 1).mean(),
        bmin_mean=bc.mean(),
        band_power=certified.mean(),
        split_power=(rlow > 0).mean(),
        split_median=np.median(rlow),
        split_mean=rlow.mean(),
        split_q=np.quantile(rlow, [0.025, 0.975]).tolist(),
        mode_k=np.argmax(np.bincount(chosen)) + 1,
    )
