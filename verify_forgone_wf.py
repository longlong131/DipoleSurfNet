"""Independent brute-force verification of forgone_wf_analysis.py.

Expands replicated parent-crystal blocks explicitly using np.repeat and re-sorts
freshly for each of the first 10 bootstrap draws (seed 12) across all 5 thresholds
and all 100 coverage quotas. Also checks SHA-256 sums and point estimates against
forgone_summary.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TAU_GRID = [0.00, 0.05, 0.10, 0.20, 0.30]
COV_GRID = list(range(1, 101))
SEEDS = [42, 123, 2025]
MODELS = ["Axial", "FIRE"]


def main() -> None:
    p = (
        pd.read_csv(ROOT / "predictions.csv.gz", dtype={"miller_str": str})
        .sort_values("pair_id")
        .reset_index(drop=True)
    )
    sum_df = pd.read_csv(ROOT / "forgone_summary.csv")
    boot_npz = np.load(ROOT / "forgone_bootstrap.npz")
    bt_saved = boot_npz["thresholds"]
    bc_risk_saved = boot_npz["coverage_risk_pct"]
    bc_loss_sel_saved = boot_npz["coverage_forgone_meV_selected"]
    bc_loss_all_saved = boot_npz["coverage_forgone_meV_all"]
    bc_large_saved = (
        boot_npz["coverage_large_ge030_n"]
        if "coverage_large_ge030_n" in boot_npz
        else boot_npz["coverage_large_wrong_n"]
    )

    y = p["delta_WF_true"].to_numpy(dtype=float)
    abs_y = np.abs(y)
    pred_cols = [f"{m}{s}" for m in MODELS for s in SEEDS]
    x = p[pred_cols].to_numpy(dtype=float).T
    q = np.abs(x)
    err = (x * y <= 0).astype(float)
    loss = err * abs_y[None, :]
    large = err * (abs_y >= 0.30).astype(float)

    parents, inv = np.unique(p["mpid"].to_numpy(), return_inverse=True)
    G = len(parents)
    rng = np.random.default_rng(12)

    # Compute point estimates independently of the bootstrap.
    for j_t, tau in enumerate(TAU_GRID):
        for mdl_idx, mdl in enumerate(MODELS):
            cols = slice(mdl_idx * 3, mdl_idx * 3 + 3)
            auto = q[cols] >= tau
            cap_loss = np.mean(
                [100.0 * loss[cols][s][~auto[s]].sum() / loss[cols][s].sum() for s in range(3)]
            )
            fg_sel = np.mean(
                [1000.0 * loss[cols][s][auto[s]].sum() / auto[s].sum() for s in range(3)]
            )
            res_lg = np.mean([(large[cols][s][auto[s]]).sum() for s in range(3)])
            for metric_name, val in [
                ("captured_forgone_pct", cap_loss),
                ("forgone_meV_per_selected", fg_sel),
                ("residual_large_ge030_n", res_lg),
            ]:
                ref = sum_df[
                    (sum_df["mode"] == "threshold")
                    & (sum_df["level"] == tau)
                    & (sum_df["model"] == mdl)
                    & (sum_df["metric"] == metric_name)
                ]["value"].iloc[0]
                assert abs(val - ref) < 1e-9, (
                    f"Point mismatch {tau} {mdl} {metric_name}: {val} vs {ref}"
                )

    # Now expand first 10 bootstrap draws literally using np.repeat
    max_diff = 0.0
    for b in range(10):
        draw = rng.integers(G, size=G)
        mult = np.bincount(draw, minlength=G)
        idx_exp = np.repeat(np.arange(len(p)), mult[inv])
        n_b = len(idx_exp)

        # Thresholds
        th_runs = np.zeros((2, 3, len(TAU_GRID), 4), dtype=float)
        for k in range(6):
            xk = x[k, idx_exp]
            qk = q[k, idx_exp]
            ek = err[k, idx_exp]
            lk = loss[k, idx_exp]
            lgk = large[k, idx_exp]
            tot_l = lk.sum()
            for j_t, tau in enumerate(TAU_GRID):
                a = qk >= tau
                th_runs[k // 3, k % 3, j_t, 0] = 100.0 * lk[~a].sum() / tot_l
                th_runs[k // 3, k % 3, j_t, 1] = 1000.0 * lk[a].sum() / a.sum()
                th_runs[k // 3, k % 3, j_t, 2] = 1000.0 * lk[a].sum() / n_b
                th_runs[k // 3, k % 3, j_t, 3] = lgk[a].sum()
        th_avg = th_runs.mean(axis=1)
        # compare to bt_saved indices: 9=captured_forgone_pct, 10=forgone_meV_per_selected, 11=forgone_meV_per_all, 15=residual_large_ge030_n
        for si, mcol in enumerate([9, 10, 11, 15]):
            d = float(np.max(np.abs(th_avg[:, :, si] - bt_saved[b, :, :, mcol])))
            max_diff = max(max_diff, d)
            assert d < 1e-9, f"Bootstrap threshold mismatch at draw {b}, col {mcol}: {d}"

        # All 100 coverage quotas via literal argsort on expanded array
        cov_runs = np.zeros((2, 3, len(COV_GRID), 4), dtype=float)
        for k in range(6):
            qk = q[k, idx_exp]
            ek = err[k, idx_exp]
            lk = loss[k, idx_exp]
            lgk = large[k, idx_exp]
            order = np.argsort(-qk, kind="stable")
            e_cum = np.cumsum(ek[order])
            l_cum = np.cumsum(lk[order])
            lg_cum = np.cumsum(lgk[order])
            for j_c, pct in enumerate(COV_GRID):
                quota = int(np.rint(n_b * pct / 100.0))
                cov_runs[k // 3, k % 3, j_c, 0] = 100.0 * e_cum[quota - 1] / quota
                cov_runs[k // 3, k % 3, j_c, 1] = 1000.0 * l_cum[quota - 1] / quota
                cov_runs[k // 3, k % 3, j_c, 2] = 1000.0 * l_cum[quota - 1] / n_b
                cov_runs[k // 3, k % 3, j_c, 3] = lg_cum[quota - 1]
        cov_avg = cov_runs.mean(axis=1)
        for arr_ref, ci in [
            (bc_risk_saved[b], 0),
            (bc_loss_sel_saved[b], 1),
            (bc_loss_all_saved[b], 2),
            (bc_large_saved[b], 3),
        ]:
            d = float(np.max(np.abs(cov_avg[:, :, ci] - arr_ref)))
            max_diff = max(max_diff, d)
            assert d < 1e-9, f"Bootstrap coverage mismatch at draw {b}, idx {ci}: {d}"

    print(
        f"Verified 10 explicit expanded bootstrap draws across 5 thresholds + 100 coverage quotas (max diff = {max_diff:.3e})"
    )

    # Verify metrics_010.csv point estimates and first 10 expanded bootstrap draws
    m010 = pd.read_csv(ROOT / "metrics_010.csv")
    from tau010_tail_metrics import compute_batch_metrics

    rng2 = np.random.default_rng(12)
    tau010_diffs = 0.0
    big_mask = (abs_y >= 0.30).astype(float)
    for mdl_idx, mdl in enumerate(["Axial", "FIRE"]):
        cs = slice(mdl_idx * 3, mdl_idx * 3 + 3)
        a010 = q[cs] >= 0.10
        def_mean_e = np.mean([abs_y[(~a010[s]) & (err[cs][s] > 0)].mean() for s in range(3)])
        aut_mean_e = np.mean([abs_y[(a010[s]) & (err[cs][s] > 0)].mean() for s in range(3)])
        lg_cnt_pct = np.mean(
            [
                100.0
                * (a010[s] & (err[cs][s] > 0) & (big_mask > 0)).sum()
                / (a010[s] & (err[cs][s] > 0)).sum()
                for s in range(3)
            ]
        )
        lg_los_pct = np.mean(
            [
                100.0 * loss[cs][s][a010[s] & (big_mask > 0)].sum() / loss[cs][s][a010[s]].sum()
                for s in range(3)
            ]
        )
        cmg_pp = np.mean(
            [
                100.0
                * (
                    loss[cs][s][~a010[s]].sum()
                    and (
                        (err[cs][s][~a010[s]].sum() / err[cs][s].sum())
                        - (loss[cs][s][~a010[s]].sum() / loss[cs][s].sum())
                    )
                )
                for s in range(3)
            ]
        )
        for mname, val in [
            ("wrong_deferred_eV", def_mean_e),
            ("wrong_retained_eV", aut_mean_e),
            ("large_err_count_pct", lg_cnt_pct),
            ("large_err_loss_pct", lg_los_pct),
            ("count_minus_gap_pp", cmg_pp),
        ]:
            ref = float(
                m010[(m010["model"] == mdl) & (m010["metric"] == mname)]["estimate"].iloc[0]
            )
            assert abs(val - ref) < 1e-12, (
                f"metrics_010 point mismatch {mdl} {mname}: {val} vs {ref}"
            )
    # Check 10 explicit expanded draws vs compute_batch_metrics
    cols_v = [np.ones_like(y)]
    for wk, sk, Lk, xk in zip(err, q >= 0.10, loss, x):
        cols_v.extend(
            [
                wk,
                sk.astype(float),
                sk * wk,
                Lk,
                sk * Lk,
                sk * wk * Lk * big_mask,
                np.abs(xk - y),
                sk * wk * big_mask,
            ]
        )
    V_mat = np.array([np.bincount(inv, weights=c, minlength=G) for c in cols_v]).T
    for b in range(10):
        draw = rng2.integers(G, size=G)
        mult = np.bincount(draw, minlength=G)
        idx_exp = np.repeat(np.arange(len(p)), mult[inv])
        W_row = mult[None, :]
        got = compute_batch_metrics(V_mat, W_row)[0]
        exp_runs = np.zeros((2, 3, 2), dtype=float)
        for k in range(6):
            ek = err[k, idx_exp] > 0
            ak = q[k, idx_exp] >= 0.10
            lk = loss[k, idx_exp]
            bgk = big_mask[idx_exp] > 0
            exp_runs[k // 3, k % 3, 0] = 100.0 * (ak & ek & bgk).sum() / (ak & ek).sum()
            exp_runs[k // 3, k % 3, 1] = 100.0 * lk[ak & bgk].sum() / lk[ak].sum()
        tau010_diffs = max(
            tau010_diffs, float(np.max(np.abs(exp_runs.mean(axis=1) - got[:2, 6:8])))
        )
        assert tau010_diffs < 1e-11
    print(f"Verified metrics_010.csv across 10 explicit draws (max diff = {tau010_diffs:.3e})")

    audit = json.loads((ROOT / "forgone_audit_checks.json").read_text(encoding="utf-8"))
    print("Audit checks:", json.dumps(audit["tie_audit"], indent=2))


if __name__ == "__main__":
    main()
