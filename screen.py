"""Fixed thresholds and matched coverage on paired out-of-fold predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
B = 10000
rng = np.random.default_rng(12)
p = pd.read_csv(out / "predictions.csv.gz").sort_values("pair_id").reset_index(drop=True)
assert p.pair_id.is_unique and p.groupby("mpid").fold.nunique().max() == 1
Y = p.delta_WF_true.to_numpy()
assert np.isfinite(Y).all() and not (Y == 0).any()
seeds = [42, 123, 2025]
names = ["Axial", "FIRE"]
x = p[[m + str(i) for m in names for i in seeds]].to_numpy().T
assert np.isfinite(x).all()
q = abs(x)
ranks = np.argsort(-q, kind="stable", axis=1)
print("predicted zeros, tied scores", [(sum(v == 0), len(v) - len(set(v))) for v in q])
tau = np.array([0.0, 0.05, 0.1, 0.2, 0.3])
grid = np.arange(1, 101)
err = (x * Y <= 0).astype(int)
# Sorting uses pair_id only as a secondary key. The magnitude of the predicted gap determines the ranking.
g, inv = np.unique(p.mpid, return_inverse=True)
G = len(g)
N = len(p)
masks = np.array(
    [
        np.ones(N, bool),
        abs(Y) < 0.05,
        (abs(Y) >= 0.05) & (abs(Y) < 0.10),
        (abs(Y) >= 0.10) & (abs(Y) < 0.30),
        abs(Y) >= 0.30,
        abs(Y) >= 0.10,
    ]
)


def aggregate(v):
    return np.bincount(inv, weights=v, minlength=G)


components = np.stack(
    [aggregate(v) for v in masks]
    + [aggregate(v) for k in range(6) for m in masks for v in (m * err[k], m * abs(x[k] - Y))]
    + [aggregate(v) for k in range(6) for t in tau for v in ((q[k] >= t), (q[k] >= t) * err[k])]
)


def div(a, b):
    return np.divide(
        a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan), where=b != 0
    )


keys = "coverage_pct selected_n wrong_n risk_pct accuracy_pct deferred_n deferred_wrong_n deferred_risk_pct captured_pct".split()


def metrics(n, w, total, wrong):
    risk = 100 * div(w, n)
    return np.stack(
        [
            100 * n / total,
            n,
            w,
            risk,
            100 - risk,
            total - n,
            wrong - w,
            100 * div(wrong - w, total - n),
            100 * div(wrong - w, wrong),
        ],
        -1,
    )


def batch(W, verify=False):
    L = len(W)
    z = W @ components.T
    counts = z[:, :6]
    raw = z[:, 6:78].reshape(L, 6, 6, 2)
    overall = div(raw, counts[:, None, :, None])
    overall[:, :, :, 0] = 100 * (1 - overall[:, :, :, 0])
    n = counts[:, 0].astype(int)
    b = z[:, 78:].reshape(L, 6, 5, 2)
    thresholds = metrics(b[:, :, :, 0], b[:, :, :, 1], n[:, None, None], raw[:, :, 0, 0, None])
    quota = np.rint(n[:, None] * grid / 100).astype(int)
    bad = np.zeros((L, 6, len(grid)))
    for k, o in enumerate(ranks):
        # Cumulative sum of multiplicities. Count only errors up to each quota,
        # including fractional traversal of the last replicated record.
        w = W[:, inv[o]].astype(np.int32)
        c = w.cumsum(1, dtype=np.int32)
        for j in range(L):
            a = c[j]
            h = quota[j]
            ix = np.searchsorted(a, h)
            e = err[k, o]
            bad[j, k] = (w[j] * e).cumsum()[ix] - (a[ix] - h) * e[ix]
            if verify and j < 4:
                ids = np.repeat(np.arange(N), W[j, inv].astype(int))
                sl = ids[np.argsort(-q[k, ids], kind="stable")]
                assert np.array_equal(err[k, sl].cumsum()[h - 1], bad[j, k])
                for i, t in enumerate(tau):
                    use = ids[q[k, ids] >= t]
                    assert len(use) == b[j, k, i, 0] and err[k, use].sum() == b[j, k, i, 1]
    cur = metrics(
        np.broadcast_to(quota[:, None, :], bad.shape),
        bad,
        n[:, None, None],
        raw[:, :, 0, 0, None],
    )
    return thresholds, cur, overall


point = batch(np.ones((1, G)), True)


def avg(t):
    return t.reshape(len(t), 2, 3, *t.shape[2:]).mean(2)


boot = []
for i in range(0, B, 80):
    draws = rng.integers(G, size=(80, G))
    W = np.array([np.bincount(v, minlength=G) for v in draws], float)
    a, b, c = batch(W, i == 0)
    boot.append((avg(a), avg(b)[:, :, :, 3], avg(c)))
bt, bc, bo = [np.concatenate(v) for v in zip(*boot)]
np.savez_compressed(out / "bootstrap.npz", thresholds=bt, risk_pct=bc, diagnostics=bo)
rows = []
runs = []
for mode, labels, cols, p0, rep in zip(
    ["threshold", "coverage", "reference"],
    [tau, grid, ["all", "lt05", "05to10", "10to30", "ge30", "ge10"]],
    [keys, keys, ["accuracy_pct", "mae_eV"]],
    point,
    [bt, bc, bo],
):
    vals = avg(p0)[0]
    for j, label in enumerate(labels):
        for k, v in enumerate(p0[0]):
            runs.append(
                dict(
                    mode=mode,
                    level=label,
                    model=names[k // 3],
                    seed=seeds[k % 3],
                    **dict(zip(cols, v[j])),
                )
            )
        for l, key in enumerate(cols):
            if mode == "coverage" and key not in ["risk_pct", "accuracy_pct"]:
                continue
            A = (
                rep[:, :, j, l]
                if mode != "coverage"
                else (rep[:, :, j] if key == "risk_pct" else 100 - rep[:, :, j])
            )
            for k, name in enumerate(names + ["Axial-FIRE"]):
                a = A[:, k] if k < 2 else A[:, 0] - A[:, 1]
                est = vals[k, j, l] if k < 2 else vals[0, j, l] - vals[1, j, l]
                interval = (
                    np.percentile(a, [2.5, 97.5]) if np.isfinite(a).all() else [np.nan] * 2
                )
                rows.append([mode, label, name, key, est, *interval])
df = pd.DataFrame(rows, columns=["mode", "level", "model", "metric", "value", "low", "high"])
df.to_csv(out / "summary.csv", index=False)
pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
print(
    df.loc[
        ((df["mode"] == "coverage") & df.level.isin([90, 95, 100]) & (df.metric == "risk_pct"))
        | ((df["mode"] == "reference") & (df.model == "Axial-FIRE"))
    ]
    .round(5)
    .to_string(index=False)
)
