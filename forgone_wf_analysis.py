"""Work function forgone at fixed thresholds and matched coverage.

Uses only stored out-of-fold predictions and parent-crystal cluster bootstrap resampling.

"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TAU_GRID = np.array([0.00, 0.05, 0.10, 0.20, 0.30], dtype=float)
COV_GRID = np.arange(1, 101, dtype=int)
SEEDS = [42, 123, 2025]
MODELS = ["Axial", "FIRE"]
B_DRAWS = 10000
RNG_SEED = 12


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num_a, den_a = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    out = np.full(num_a.shape, np.nan, dtype=float)
    mask = den_a != 0
    out[mask] = num_a[mask] / den_a[mask]
    return out


def main() -> None:
    pred_path = ROOT / "predictions.csv.gz"
    slab_path = ROOT / "slab.csv.gz"
    p = (
        pd.read_csv(pred_path, dtype={"miller_str": str})
        .sort_values("pair_id")
        .reset_index(drop=True)
    )
    slabs = pd.read_csv(slab_path)

    # Strict input & integrity assertions
    assert len(p) == 10921, f"Expected 10921 pairs, got {len(p)}"
    assert p["pair_id"].is_unique, "Duplicate pair_id detected"
    assert p["mpid"].nunique() == 3475, f"Expected 3475 parents, got {p['mpid'].nunique()}"
    assert p.groupby("mpid")["fold"].nunique().max() == 1, "Parent split across folds"

    y = p["delta_WF_true"].to_numpy(dtype=float)
    assert np.isfinite(y).all(), "Non-finite delta_WF_true"
    n_true_zero = int((y == 0).sum())
    assert n_true_zero == 0, f"Unexpected exact zero true differences: {n_true_zero}"

    pred_cols = [f"{m}{s}" for m in MODELS for s in SEEDS]
    x = p[pred_cols].to_numpy(dtype=float).T  # (6, N)
    assert np.isfinite(x).all(), "Non-finite model predictions"

    # Cross-check predictions.csv.gz against slab.csv.gz
    slab_map_wf = dict(zip(slabs["dedup_id"], slabs["WF"]))
    max_true_diff = float(
        np.max(
            np.abs((p["dedup_id_A"].map(slab_map_wf) - p["dedup_id_B"].map(slab_map_wf)) - y)
        )
    )
    assert max_true_diff < 1e-6, f"True dWF mismatch vs slab.csv.gz: {max_true_diff}"
    max_pred_diff = {}
    for col in pred_cols:
        sm = dict(zip(slabs["dedup_id"], slabs[col]))
        diff = float(
            np.max(np.abs((p["dedup_id_A"].map(sm) - p["dedup_id_B"].map(sm)) - p[col]))
        )
        assert diff < 1e-6, f"Pred mismatch on {col}: {diff}"
        max_pred_diff[col] = diff

    q = np.abs(x)
    abs_y = np.abs(y)
    # A predicted tie counts as an incorrect order.
    err = ((x * y) <= 0).astype(float)
    err_strict = ((x * y) < 0).astype(float)
    assert np.array_equal(err, err_strict), "Predicted zero caused <= vs < divergence"

    forgone = err * abs_y[None, :]  # L = |d| * m
    large_flag = (abs_y >= 0.30).astype(float)
    large_err = err * large_flag[None, :]

    tie_audit = {}
    for idx, col in enumerate(pred_cols):
        n_zeros = int((q[idx] == 0).sum())
        n_tied_q = int(len(q[idx]) - len(np.unique(q[idx])))
        n_on_tau = {str(t): int((q[idx] == t).sum()) for t in TAU_GRID}
        tie_audit[col] = {
            "pred_zeros": n_zeros,
            "tied_abs_pred": n_tied_q,
            "exact_on_tau": n_on_tau,
        }
        assert n_zeros == 0, f"Exact zero prediction in {col}"

    audit_info = {
        "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
        "slab_sha256": hashlib.sha256(slab_path.read_bytes()).hexdigest(),
        "n_pairs": int(len(p)),
        "n_parents": int(p["mpid"].nunique()),
        "true_zeros": n_true_zero,
        "min_abs_true_eV": float(abs_y.min()),
        "max_slab_reconcile_true_diff": max_true_diff,
        "max_slab_reconcile_pred_diff": max_pred_diff,
        "tie_audit": tie_audit,
        "rng_seed": RNG_SEED,
        "n_bootstrap": B_DRAWS,
    }
    (ROOT / "forgone_audit_checks.json").write_text(
        json.dumps(audit_info, indent=2), encoding="utf-8"
    )

    # Cluster aggregation setup (pair_id-sorted, stable descending |d_hat| tie-broken by ascending pair_id)
    ranks = np.argsort(-q, kind="stable", axis=1)  # (6, N)
    parents, inv = np.unique(p["mpid"].to_numpy(), return_inverse=True)
    G = len(parents)
    N = len(p)

    # Components per parent cluster g:
    # [0]: n_pairs_g
    # [1..6]: total_err_g for 6 model-seeds
    # [7..12]: total_forgone_eV_g for 6 model-seeds
    # [13..18]: total_large_err_g (|d| >= 0.30 eV) for 6 model-seeds
    # [19..138]: for each k in 6, each tau in 5: (auto_n, auto_err, auto_forgone_eV, auto_large_err) -> 6*5*4 = 120 cols
    def agg(vec: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=vec, minlength=G)

    comp_list = [agg(np.ones(N, dtype=float))]
    for k in range(6):
        comp_list.append(agg(err[k]))
    for k in range(6):
        comp_list.append(agg(forgone[k]))
    for k in range(6):
        comp_list.append(agg(large_err[k]))
    for k in range(6):
        for tau in TAU_GRID:
            auto = (q[k] >= tau).astype(float)
            comp_list.append(agg(auto))
            comp_list.append(agg(auto * err[k]))
            comp_list.append(agg(auto * forgone[k]))
            comp_list.append(agg(auto * large_err[k]))
    components = np.stack(comp_list, axis=0)  # (139, G)

    # Metrics vector order (16 metrics per condition):
    thresh_metrics = [
        "coverage_pct",
        "selected_n",
        "wrong_n",
        "risk_pct",
        "accuracy_pct",
        "deferred_n",
        "deferred_wrong_n",
        "deferred_risk_pct",
        "captured_count_pct",
        "captured_forgone_pct",
        "forgone_meV_per_selected",
        "forgone_meV_per_all",
        "total_forgone_eV_auto",
        "total_forgone_eV_all",
        "total_forgone_eV_deferred",
        "residual_large_ge030_n",
        "deferred_large_ge030_n",
        "mean_forgone_given_wrong_eV",
    ]
    cov_metrics = [
        "coverage_pct",
        "selected_n",
        "wrong_n",
        "risk_pct",
        "accuracy_pct",
        "captured_count_pct",
        "captured_forgone_pct",
        "forgone_meV_per_selected",
        "forgone_meV_per_all",
        "total_forgone_eV_auto",
        "large_wrong_ge030_n",
    ]

    def eval_batch(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute threshold tensor (L, 6, 5, 18) and coverage tensor (L, 6, 100, 11)."""
        L = len(W)
        z = W @ components.T  # (L, 139)
        n_tot = z[:, 0]  # (L,)
        tot_err = z[:, 1:7]  # (L, 6)
        tot_loss = z[:, 7:13]  # (L, 6)
        tot_large = z[:, 13:19]  # (L, 6)
        th = z[:, 19:].reshape(L, 6, len(TAU_GRID), 4)

        auto_n = th[:, :, :, 0]
        auto_err = th[:, :, :, 1]
        auto_loss = th[:, :, :, 2]
        auto_large = th[:, :, :, 3]

        n3 = n_tot[:, None, None]
        te3 = tot_err[:, :, None]
        tl3 = tot_loss[:, :, None]
        tlg3 = tot_large[:, :, None]

        def_n = n3 - auto_n
        def_err = te3 - auto_err
        def_loss = tl3 - auto_loss
        def_large = tlg3 - auto_large

        risk = 100.0 * safe_div(auto_err, auto_n)
        def_risk = 100.0 * safe_div(def_err, def_n)
        th_out = np.stack(
            [
                100.0 * safe_div(auto_n, n3),
                auto_n,
                auto_err,
                risk,
                100.0 - risk,
                def_n,
                def_err,
                def_risk,
                100.0 * safe_div(def_err, te3),
                100.0 * safe_div(def_loss, tl3),
                1000.0 * safe_div(auto_loss, auto_n),
                1000.0 * safe_div(auto_loss, n3),
                auto_loss,
                np.broadcast_to(tl3, auto_loss.shape),
                def_loss,
                auto_large,
                def_large,
                safe_div(auto_loss, auto_err),
            ],
            axis=-1,
        )  # (L, 6, 5, 18)

        # Matched coverage quotas 1..100%
        quotas = np.rint(n_tot[:, None] * COV_GRID[None, :] / 100.0).astype(
            np.int32
        )  # (L, 100)
        c_err = np.zeros((L, 6, len(COV_GRID)), dtype=float)
        c_loss = np.zeros((L, 6, len(COV_GRID)), dtype=float)
        c_large = np.zeros((L, 6, len(COV_GRID)), dtype=float)

        W_i32 = W.astype(np.int32)
        for k in range(6):
            o = ranks[k]
            e_ord = err[k, o]
            l_ord = forgone[k, o]
            lg_ord = large_err[k, o]
            inv_o = inv[o]
            for j in range(L):
                wj = W_i32[j, inv_o]
                w_cum = np.cumsum(wj, dtype=np.int32)
                h = quotas[j]
                ix = np.searchsorted(w_cum, h, side="left")
                rem = w_cum[ix] - h
                we = np.cumsum(wj * e_ord, dtype=float)
                wl = np.cumsum(wj * l_ord, dtype=float)
                wlg = np.cumsum(wj * lg_ord, dtype=float)
                c_err[j, k] = we[ix] - rem * e_ord[ix]
                c_loss[j, k] = wl[ix] - rem * l_ord[ix]
                c_large[j, k] = wlg[ix] - rem * lg_ord[ix]

        q3 = np.broadcast_to(quotas[:, None, :], c_err.shape).astype(float)
        n3c = n_tot[:, None, None]
        te3c = tot_err[:, :, None]
        tl3c = tot_loss[:, :, None]
        risk_c = 100.0 * safe_div(c_err, q3)
        cov_out = np.stack(
            [
                100.0 * safe_div(q3, n3c),
                q3,
                c_err,
                risk_c,
                100.0 - risk_c,
                100.0 * safe_div(te3c - c_err, te3c),
                100.0 * safe_div(tl3c - c_loss, tl3c),
                1000.0 * safe_div(c_loss, q3),
                1000.0 * safe_div(c_loss, n3c),
                c_loss,
                c_large,
            ],
            axis=-1,
        )  # (L, 6, 100, 11)
        return th_out, cov_out

    def avg_seeds(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(len(arr), 2, 3, *arr.shape[2:]).mean(axis=2)

    # Point estimates (all 3,475 parents once)
    W0 = np.ones((1, G), dtype=float)
    pt_th, pt_cov = eval_batch(W0)
    pt_th_avg = avg_seeds(pt_th)[0]  # (2, 5, 18)
    pt_cov_avg = avg_seeds(pt_cov)[0]  # (2, 100, 11)

    # 10,000 parent-crystal bootstrap draws with RNG_SEED = 12 (identical stream to screen.py)
    rng = np.random.default_rng(RNG_SEED)
    bt_list, bc_list = [], []
    batch_sz = 100
    for i in range(0, B_DRAWS, batch_sz):
        cur_b = min(batch_sz, B_DRAWS - i)
        draws = rng.integers(G, size=(cur_b, G))
        W = np.array([np.bincount(d, minlength=G) for d in draws], dtype=float)
        th_b, cov_b = eval_batch(W)
        bt_list.append(avg_seeds(th_b))
        bc_list.append(avg_seeds(cov_b))
    bt = np.concatenate(bt_list, axis=0)  # (10000, 2, 5, 18)
    bc = np.concatenate(bc_list, axis=0)  # (10000, 2, 100, 11)

    # Save compressed bootstrap arrays for key coverage metrics
    np.savez_compressed(
        ROOT / "forgone_bootstrap.npz",
        thresholds=bt,
        coverage_risk_pct=bc[:, :, :, 3],
        coverage_forgone_meV_selected=bc[:, :, :, 7],
        coverage_forgone_meV_all=bc[:, :, :, 8],
        coverage_large_wrong_n=bc[:, :, :, 10],
    )

    # Build forgone_runs.csv and forgone_summary.csv
    run_rows = []
    for mode, levels, mnames, p0 in [
        ("threshold", TAU_GRID, thresh_metrics, pt_th[0]),
        ("coverage", COV_GRID, cov_metrics, pt_cov[0]),
    ]:
        for j, lv in enumerate(levels):
            for k_idx in range(6):
                row = {
                    "mode": mode,
                    "level": float(lv) if mode == "threshold" else int(lv),
                    "model": MODELS[k_idx // 3],
                    "seed": SEEDS[k_idx % 3],
                }
                for m_idx, mname in enumerate(mnames):
                    row[mname] = float(p0[k_idx, j, m_idx])
                run_rows.append(row)
    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(ROOT / "forgone_runs.csv", index=False)

    sum_rows = []
    for mode, levels, mnames, pt_avg, rep in [
        ("threshold", TAU_GRID, thresh_metrics, pt_th_avg, bt),
        ("coverage", COV_GRID, cov_metrics, pt_cov_avg, bc),
    ]:
        for j, lv in enumerate(levels):
            lv_val = float(lv) if mode == "threshold" else int(lv)
            for m_idx, mname in enumerate(mnames):
                for mdl_idx, mdl_name in enumerate(["Axial", "FIRE", "Axial-FIRE"]):
                    if mdl_idx < 2:
                        est = float(pt_avg[mdl_idx, j, m_idx])
                        arr = rep[:, mdl_idx, j, m_idx]
                    else:
                        est = float(pt_avg[0, j, m_idx] - pt_avg[1, j, m_idx])
                        arr = rep[:, 0, j, m_idx] - rep[:, 1, j, m_idx]
                    if np.isfinite(arr).all():
                        lo, hi = np.percentile(arr, [2.5, 97.5])
                    else:
                        lo, hi = np.nan, np.nan
                    sum_rows.append(
                        {
                            "mode": mode,
                            "level": lv_val,
                            "model": mdl_name,
                            "metric": mname,
                            "value": est,
                            "low": float(lo),
                            "high": float(hi),
                        }
                    )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(ROOT / "forgone_summary.csv", index=False)

    # Compare shared metrics with screen.py
    old_sum = pd.read_csv(ROOT / "summary.csv")
    metric_map = {
        "coverage_pct": "coverage_pct",
        "selected_n": "selected_n",
        "wrong_n": "wrong_n",
        "risk_pct": "risk_pct",
        "accuracy_pct": "accuracy_pct",
        "deferred_n": "deferred_n",
        "deferred_wrong_n": "deferred_wrong_n",
        "deferred_risk_pct": "deferred_risk_pct",
        "captured_pct": "captured_count_pct",
    }
    max_diff_old = 0.0
    for old_m, new_m in metric_map.items():
        sub_old = old_sum[
            (old_sum["metric"] == old_m) & (old_sum["mode"].isin(["threshold", "coverage"]))
        ]
        for row in sub_old.itertuples():
            hit = sum_df[
                (sum_df["mode"] == row.mode)
                & (sum_df["level"] == float(row.level))
                & (sum_df["model"] == row.model)
                & (sum_df["metric"] == new_m)
            ]
            assert len(hit) == 1, f"Missing match for {row}"
            rnew = hit.iloc[0]
            for col in ["value", "low", "high"]:
                ov = getattr(row, col)
                nv = rnew[col]
                if np.isnan(ov) and np.isnan(nv):
                    continue
                d = abs(ov - nv)
                max_diff_old = max(max_diff_old, d)
                assert d < 1e-9, (
                    f"Difference from summary.csv at {row.mode} {row.level} {row.model} {old_m} {col}: old={ov} new={nv}"
                )
    print(f"Maximum deviation from summary.csv (max diff = {max_diff_old:.3e})")

    # Consistent mistakes audit (Axial auto-selected & wrong in all 3 seeds at tau=0.10 eV)
    ax_sel_10 = (q[:3] >= 0.10).all(axis=0)
    ax_err_all = (err[:3] > 0.5).all(axis=0)
    fi_sel_10 = (q[3:] >= 0.10).all(axis=0)
    fi_err_all = (err[3:] > 0.5).all(axis=0)
    cm_mask = ax_sel_10 & ax_err_all
    cm = p.loc[cm_mask].copy()
    cm["abs_delta_WF_true"] = cm["delta_WF_true"].abs()
    cm["ge_030_eV"] = cm["abs_delta_WF_true"] >= 0.30
    cm["FIRE_all3_auto_010"] = fi_sel_10[cm_mask]
    cm["FIRE_all3_wrong"] = fi_err_all[cm_mask]
    cm["Axial_3seed_mean_pred"] = x[:3, cm_mask].mean(axis=0)
    cm["FIRE_3seed_mean_pred"] = x[3:, cm_mask].mean(axis=0)
    cm = cm.sort_values("abs_delta_WF_true", ascending=False).reset_index(drop=True)
    cm.to_csv(ROOT / "consistent_mistakes_audit.csv", index=False)
    print(
        f"Consistent Axial errors at tau=0.10: total={len(cm)}, |d|>=0.30 eV={int(cm['ge_030_eV'].sum())}, also FIRE all3 wrong={int(cm['FIRE_all3_wrong'].sum())}"
    )

    print("Wrote forgone_summary.csv and per-run results.")


if __name__ == "__main__":
    main()
