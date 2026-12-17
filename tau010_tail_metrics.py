"""Compute tau = 0.10 eV deferred vs residual tail work-function-forgone metrics with shared parent bootstrap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ["Axial", "FIRE"]
SEEDS = [42, 123, 2025]
TAU = 0.10
N_BOOT = 10_000
RNG_SEED = 12


def compute_batch_metrics(V: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
    """Compute (B, 3, 11) metrics for Axial, FIRE, Axial-FIRE from per-parent sums V."""
    h = V.sum(axis=0, keepdims=True) if W is None else (W @ V)
    n = h[:, :1]
    rest = h[:, 1:].reshape(len(h), 6, 8)
    # per run cols: 0=w, 1=auto, 2=auto_w, 3=L, 4=auto_L, 5=auto_w_L_big, 6=abs_err, 7=auto_w_big
    w = rest[:, :, 0]
    auto = rest[:, :, 1]
    aw = rest[:, :, 2]
    L = rest[:, :, 3]
    aL = rest[:, :, 4]
    aL_big = rest[:, :, 5]
    ae = rest[:, :, 6]
    aw_big = rest[:, :, 7]

    def_w = w - aw
    def_L = L - aL

    arr = np.stack(
        [
            1000.0 * ae / n,
            100.0 * (1.0 - auto / n),
            100.0 * def_w / w,
            100.0 * def_L / L,
            100.0 * aw / auto,
            1000.0 * aL / auto,
            100.0 * aw_big / aw,
            100.0 * aL_big / aL,
            aL / aw,
            def_L / def_w,
            100.0 * (def_w / w - def_L / L),
        ],
        axis=2,
    ).reshape(len(h), 2, 3, 11)
    u = arr.mean(axis=2)
    return np.concatenate([u, u[:, 0:1, :] - u[:, 1:2, :]], axis=1)


def main() -> None:
    p = (
        pd.read_csv(ROOT / "predictions.csv.gz", dtype={"miller_str": str})
        .sort_values("pair_id")
        .reset_index(drop=True)
    )
    parents, inv = np.unique(p["mpid"].to_numpy(), return_inverse=True)
    G = len(parents)
    y = p["delta_WF_true"].to_numpy(dtype=float)
    abs_y = np.abs(y)
    big = (abs_y >= 0.30).astype(float)
    pred_cols = [f"{m}{s}" for m in MODELS for s in SEEDS]
    x = p[pred_cols].to_numpy(dtype=float).T

    w = (x * y <= 0.0).astype(float)
    s = (np.abs(x) >= TAU).astype(float)
    L = w * abs_y[None, :]
    cols = [np.ones_like(y)]
    for wk, sk, Lk, xk in zip(w, s, L, x):
        cols.extend(
            [wk, sk, sk * wk, Lk, sk * Lk, sk * wk * Lk * big, np.abs(xk - y), sk * wk * big]
        )
    V = np.array([np.bincount(inv, weights=c, minlength=G) for c in cols]).T

    pt = compute_batch_metrics(V)[0]
    rng = np.random.default_rng(RNG_SEED)
    draws = []
    chunk = 80
    for start in range(0, N_BOOT, chunk):
        m = min(chunk, N_BOOT - start)
        W = np.stack([np.bincount(r, minlength=G) for r in rng.integers(G, size=(m, G))])
        draws.append(compute_batch_metrics(V, W))
    boot = np.concatenate(draws, axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

    names = [
        "mae_meV",
        "deferred_pct",
        "caught_count_pct",
        "caught_gap_pct",
        "risk_pct",
        "loss_meV",
        "large_err_count_pct",
        "large_err_loss_pct",
        "wrong_retained_eV",
        "wrong_deferred_eV",
        "count_minus_gap_pp",
    ]
    rows = []
    for j, mdl in enumerate(["Axial", "FIRE", "Axial-FIRE"]):
        for i, met in enumerate(names):
            rows.append((mdl, met, float(pt[j, i]), float(lo[j, i]), float(hi[j, i])))
    out = pd.DataFrame(rows, columns=["model", "metric", "estimate", "low", "high"])
    out.to_csv(ROOT / "metrics_010.csv", index=False)
    print("Saved metrics_010.csv:", len(out), "rows")


if __name__ == "__main__":
    main()
