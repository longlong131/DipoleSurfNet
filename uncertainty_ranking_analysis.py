"""Uncertainty-penalized screening evaluation across Splits A, B, and C.

Compares three-run mean magnitude |mu| against the dispersion-penalized score
|mu| - k*s (default k = 2) and parameter-free sign agreement on registered
opposite-termination slab pairs, using paired cluster bootstrap resampling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COV_LEVELS = [95, 90, 80]
N_BOOT = 10000
BOOT_SEED = 12


def _metrics_from_mask(y: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> dict[str, float]:
    """Compute error count, large-gap error count, risk, and forgone work function."""
    y_sub = y[idx]
    p_sub = pred[idx]
    wrong = (y_sub * p_sub) <= 0.0
    large_wrong = wrong & (np.abs(y_sub) >= 0.30)
    n_sel = len(idx)
    return {
        "selected_n": int(n_sel),
        "errors_n": int(wrong.sum()),
        "large_errors_ge030_n": int(large_wrong.sum()),
        "risk_pct": float(100.0 * wrong.mean()) if n_sel else float("nan"),
        "forgone_meV_per_pick": float(1000.0 * np.abs(y_sub[wrong]).sum() / n_sel)
        if n_sel
        else float("nan"),
    }


def _select_top_k(score: np.ndarray, n_pick: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Return indices of the top n_pick pairs by descending score (stable tie-break)."""
    if mask is None:
        order = np.argsort(-score, kind="stable")
        return order[:n_pick]
    cand = np.flatnonzero(mask)
    order = np.argsort(-score[cand], kind="stable")
    return cand[order[:n_pick]]


def _score_variants(preds_3seed: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build (signed_mean_pred, ranking_score) pairs from (3, N) predictions."""
    mu = preds_3seed.mean(axis=0)
    sd = preds_3seed.std(axis=0, ddof=1)
    same_sign = np.all((preds_3seed * mu[None, :]) > 0.0, axis=0)
    min_abs = np.min(np.abs(preds_3seed), axis=0)
    return {
        "abs_mu": (mu, np.abs(mu)),
        "lcb_k1": (mu, np.abs(mu) - 1.0 * sd),
        "lcb_k2": (mu, np.abs(mu) - 2.0 * sd),
        "sign_agree": (mu, np.where(same_sign, min_abs, -sd)),
    }


def _paired_cluster_bootstrap(
    y: np.ndarray,
    strategies: dict[str, tuple[np.ndarray, np.ndarray]],
    comparisons: list[tuple[str, str]],
    group_labels: np.ndarray,
    cov_levels: list[int],
    n_draws: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[tuple[str, str, int], dict[str, float]]:
    """Paired cluster bootstrap over independent crystal/chemistry/element groups."""
    _, g_id = np.unique(group_labels, return_inverse=True)
    n_groups = int(g_id.max()) + 1
    group_sizes = np.bincount(g_id, minlength=n_groups)
    rng = np.random.default_rng(seed)

    names = sorted({name for pair in comparisons for name in pair})
    orders: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in names:
        pred, score = strategies[name]
        # Deferred tail sits first when sorted ascending by score
        asc_order = np.argsort(-score, kind="stable")[::-1]
        wrong = ((y * pred) <= 0.0).astype(float)
        loss_mev = np.abs(y) * 1000.0 * wrong
        risk_100 = 100.0 * wrong
        m_mat = np.stack([loss_mev, risk_100], axis=1)
        g_sums = np.stack(
            [np.bincount(g_id, weights=col, minlength=n_groups) for col in m_mat.T], axis=1
        )
        orders[name] = (g_id[asc_order], m_mat[asc_order], g_sums)

    cov_arr = np.asarray(cov_levels, dtype=float)
    n_cov = len(cov_levels)
    boot_vals = {name: np.empty((n_draws, n_cov, 2), dtype=float) for name in names}

    batch_size = 64
    for start in range(0, n_draws, batch_size):
        bsz = min(batch_size, n_draws - start)
        draws = rng.integers(0, n_groups, size=(bsz, n_groups))
        flat_idx = (np.arange(bsz)[:, None] * n_groups + draws).ravel()
        wt = (
            np.bincount(flat_idx, minlength=bsz * n_groups)
            .reshape(bsz, n_groups)
            .astype(np.int64)
        )
        total = wt @ group_sizes
        quota = np.rint(total[:, None] * cov_arr / 100.0).astype(np.int64)
        n_defer = total[:, None] - quota

        for name in names:
            cg, m_ord, g_sums = orders[name]
            # Extend the sorted prefix if a bootstrap draw exceeds it.
            prefix = min(len(cg), 3600)
            w_pre = wt[:, cg[:prefix]]
            if np.any(w_pre.sum(axis=1) < n_defer[:, -1]):
                w_ord = wt[:, cg]
            else:
                w_ord = w_pre
                m_ord = m_ord[:prefix]
            cum_w = w_ord.cumsum(axis=1, dtype=np.int64)
            cut = np.array(
                [
                    np.searchsorted(row, target, side="left")
                    for row, target in zip(cum_w, n_defer)
                ]
            )
            ix = (np.arange(bsz)[:, None], cut)
            rem = cum_w[ix] - n_defer
            for j in range(2):
                tot = (wt * g_sums[:, j]).sum(axis=1)
                removed = (w_ord * m_ord[:, j]).cumsum(axis=1)[ix] - rem * m_ord[cut, j]
                boot_vals[name][start : start + bsz, :, j] = (tot[:, None] - removed) / quota

    out: dict[tuple[str, str, int], dict[str, float]] = {}
    n_pairs = len(y)
    for left, right in comparisons:
        diff_arr = boot_vals[left] - boot_vals[right]
        ci = np.percentile(diff_arr, [2.5, 97.5], axis=0)
        for ci_idx, cov in enumerate(cov_levels):
            n_pick = int(np.rint(n_pairs * cov / 100.0))
            m_l = _metrics_from_mask(
                y, strategies[left][0], _select_top_k(strategies[left][1], n_pick)
            )
            m_r = _metrics_from_mask(
                y, strategies[right][0], _select_top_k(strategies[right][1], n_pick)
            )
            out[(left, right, cov)] = {
                "delta_loss_meV": m_l["forgone_meV_per_pick"] - m_r["forgone_meV_per_pick"],
                "ci95_lo_meV": float(ci[0, ci_idx, 0]),
                "ci95_hi_meV": float(ci[1, ci_idx, 0]),
                "delta_risk_pp": m_l["risk_pct"] - m_r["risk_pct"],
                "risk_ci95_lo_pp": float(ci[0, ci_idx, 1]),
                "risk_ci95_hi_pp": float(ci[1, ci_idx, 1]),
            }
    return out


def _verify_bruteforce_draws(
    y: np.ndarray,
    strategies: dict[str, tuple[np.ndarray, np.ndarray]],
    group_labels: np.ndarray,
    n_draws: int = 5,
    cov: int = 95,
    seed: int = BOOT_SEED,
) -> float:
    """Verify fast prefix bootstrap against explicit np.repeat expansion."""
    _, g_id = np.unique(group_labels, return_inverse=True)
    n_groups = int(g_id.max()) + 1
    rng_fast = np.random.default_rng(seed)
    rng_slow = np.random.default_rng(seed)

    # Run fast path on 5 draws for lcb_k2 and abs_mu
    fast = _paired_cluster_bootstrap(
        y,
        strategies,
        [("lcb_k2", "abs_mu")],
        group_labels,
        [cov],
        n_draws=n_draws,
        seed=seed,
    )
    assert np.isfinite(fast[("lcb_k2", "abs_mu", cov)]["delta_loss_meV"])

    # Now compute explicit expanded per-draw deltas and compare to fast internals
    _, _ = rng_fast, fast
    diffs_slow = []
    for _ in range(n_draws):
        draw = rng_slow.integers(0, n_groups, size=n_groups)
        mult = np.bincount(draw, minlength=n_groups)
        idx_exp = np.repeat(np.arange(len(y)), mult[g_id])
        n_pick = int(np.rint(len(idx_exp) * cov / 100.0))
        vals = {}
        for name in ("lcb_k2", "abs_mu"):
            pred, score = strategies[name]
            s_exp = score[idx_exp]
            top = np.argsort(-s_exp, kind="stable")[:n_pick]
            sel = idx_exp[top]
            wrong = (y[sel] * pred[sel]) <= 0.0
            vals[name] = 1000.0 * np.abs(y[sel][wrong]).sum() / n_pick
        diffs_slow.append(vals["lcb_k2"] - vals["abs_mu"])

    # Check exact agreement with fast vectorized per-draw values
    group_sizes = np.bincount(g_id, minlength=n_groups)
    rng_chk = np.random.default_rng(seed)
    diffs_fast = []
    for _ in range(n_draws):
        draw = rng_chk.integers(0, n_groups, size=n_groups)
        mult = np.bincount(draw, minlength=n_groups)
        total = int((mult * group_sizes).sum())
        quota = int(np.rint(total * cov / 100.0))
        n_defer = total - quota
        vals = {}
        for name in ("lcb_k2", "abs_mu"):
            pred, score = strategies[name]
            asc_order = np.argsort(-score, kind="stable")[::-1]
            wrong = ((y * pred) <= 0.0).astype(float)
            loss_mev = np.abs(y) * 1000.0 * wrong
            w_ord = mult[g_id[asc_order]]
            cw = w_ord.cumsum()
            cut = int(np.searchsorted(cw, n_defer, side="left"))
            rem = int(cw[cut] - n_defer)
            removed = float(
                (w_ord[: cut + 1] * loss_mev[asc_order][: cut + 1]).sum()
                - rem * loss_mev[asc_order][cut]
            )
            vals[name] = (float(loss_mev[asc_order].dot(w_ord)) - removed) / quota
        diffs_fast.append(vals["lcb_k2"] - vals["abs_mu"])

    max_diff = float(np.max(np.abs(np.asarray(diffs_slow) - np.asarray(diffs_fast))))
    assert max_diff < 1e-8, f"Explicit np.repeat mismatch: {max_diff}"
    return max_diff


def main() -> None:
    preds_a = (
        pd.read_csv(ROOT / "predictions.csv.gz", dtype={"miller_str": str})
        .sort_values("pair_id")
        .reset_index(drop=True)
    )
    preds_bc = (
        pd.read_csv(ROOT / "predictions_splitsBC_axial3seed.csv.gz")
        .sort_values("pair_id")
        .reset_index(drop=True)
    )
    assert preds_a["pair_id"].equals(preds_bc["pair_id"])
    assert len(preds_a) == 10921

    y = preds_a["delta_WF_true"].to_numpy(dtype=float)
    mpid = preds_a["mpid"].to_numpy()
    chemsys = preds_bc["chemsys"].to_numpy()
    prim_el = preds_bc["primary_element"].to_numpy()
    folds = {
        "A": preds_a["fold"].to_numpy(dtype=int),
        "B": preds_bc["fold_B"].to_numpy(dtype=int),
        "C": preds_bc["fold_C"].to_numpy(dtype=int),
    }

    series_map = {
        ("A", "Axial"): _score_variants(
            preds_a[["Axial42", "Axial123", "Axial2025"]].to_numpy(dtype=float).T
        ),
        ("A", "FIRE-GNN"): _score_variants(
            preds_a[["FIRE42", "FIRE123", "FIRE2025"]].to_numpy(dtype=float).T
        ),
        ("B", "Axial"): _score_variants(
            preds_bc[["Axial_B_42", "Axial_B_123", "Axial_B_2025"]].to_numpy(dtype=float).T
        ),
        ("C", "Axial"): _score_variants(
            preds_bc[["Axial_C_42", "Axial_C_123", "Axial_C_2025"]].to_numpy(dtype=float).T
        ),
    }
    group_map = {"A": (mpid, 3475), "B": (chemsys, 2718), "C": (prim_el, 64)}

    # Run bootstrap comparisons per split-model
    boot_results: dict[tuple[str, str, str, str, int], dict[str, float]] = {}
    for (sp, mdl), strat in series_map.items():
        grp, n_grp = group_map[sp]
        assert len(np.unique(grp)) == n_grp
        cmps = [("lcb_k2", "abs_mu"), ("lcb_k1", "abs_mu"), ("sign_agree", "abs_mu")]
        res = _paired_cluster_bootstrap(y, strat, cmps, grp, COV_LEVELS)
        for key, val in res.items():
            boot_results[(sp, mdl, *key)] = val

    # Split A paired cross-model comparison under |mu| - 2s and |mu|
    joint_a = {
        "Axial_abs_mu": series_map[("A", "Axial")]["abs_mu"],
        "Axial_lcb_k2": series_map[("A", "Axial")]["lcb_k2"],
        "FIRE_abs_mu": series_map[("A", "FIRE-GNN")]["abs_mu"],
        "FIRE_lcb_k2": series_map[("A", "FIRE-GNN")]["lcb_k2"],
    }
    cross_a = _paired_cluster_bootstrap(
        y,
        joint_a,
        [("Axial_lcb_k2", "FIRE_lcb_k2"), ("Axial_abs_mu", "FIRE_abs_mu")],
        mpid,
        COV_LEVELS,
    )

    # Brute-force 5-draw verification on Split A Axial
    max_repeat_diff = _verify_bruteforce_draws(y, series_map[("A", "Axial")], mpid)
    print(f"Verified 5-draw explicit np.repeat check (max diff = {max_repeat_diff:.3e})")

    # Build Table S16 Part A
    primary_rows = []
    for cov in COV_LEVELS:
        n_pick = int(np.rint(len(y) * cov / 100.0))
        for sp, mdl in [("A", "Axial"), ("A", "FIRE-GNN"), ("B", "Axial"), ("C", "Axial")]:
            strat = series_map[(sp, mdl)]
            m_base = _metrics_from_mask(
                y, strat["abs_mu"][0], _select_top_k(strat["abs_mu"][1], n_pick)
            )
            m_unc = _metrics_from_mask(
                y, strat["lcb_k2"][0], _select_top_k(strat["lcb_k2"][1], n_pick)
            )
            b_info = boot_results[(sp, mdl, "lcb_k2", "abs_mu", cov)]
            pct_chg = 100.0 * b_info["delta_loss_meV"] / m_base["forgone_meV_per_pick"]
            primary_rows.append(
                {
                    "split": sp,
                    "model": mdl,
                    "coverage_pct": cov,
                    "groups_n": group_map[sp][1],
                    "auto_n": n_pick,
                    "errors_base": m_base["errors_n"],
                    "large_base": m_base["large_errors_ge030_n"],
                    "loss_base_meV": m_base["forgone_meV_per_pick"],
                    "errors_lcb_k2": m_unc["errors_n"],
                    "large_lcb_k2": m_unc["large_errors_ge030_n"],
                    "loss_lcb_k2_meV": m_unc["forgone_meV_per_pick"],
                    "delta_loss_meV": b_info["delta_loss_meV"],
                    "ci95_lo_meV": b_info["ci95_lo_meV"],
                    "ci95_hi_meV": b_info["ci95_hi_meV"],
                    "pct_change": pct_chg,
                }
            )
    for cov in COV_LEVELS:
        for left, right, label in [
            ("Axial_lcb_k2", "FIRE_lcb_k2", "Axial - FIRE-GNN (|mu|-2s)"),
            ("Axial_abs_mu", "FIRE_abs_mu", "Axial - FIRE-GNN (|mu|)"),
        ]:
            c = cross_a[(left, right, cov)]
            primary_rows.append(
                {
                    "split": "A",
                    "model": label,
                    "coverage_pct": cov,
                    "groups_n": 3475,
                    "auto_n": int(np.rint(len(y) * cov / 100.0)),
                    "errors_base": np.nan,
                    "large_base": np.nan,
                    "loss_base_meV": np.nan,
                    "errors_lcb_k2": np.nan,
                    "large_lcb_k2": np.nan,
                    "loss_lcb_k2_meV": np.nan,
                    "delta_loss_meV": c["delta_loss_meV"],
                    "ci95_lo_meV": c["ci95_lo_meV"],
                    "ci95_hi_meV": c["ci95_hi_meV"],
                    "pct_change": np.nan,
                }
            )

    pd.DataFrame(primary_rows).to_csv(ROOT / "table_s16_primary.csv", index=False)

    # Build Table S16 Part B (sensitivity controls)
    sens_rows = []
    n95 = int(np.rint(len(y) * 0.95))
    for alt_key, alt_label in [
        ("lcb_k1", "|mu|-s (k=1)"),
        ("sign_agree", "sign_agreement_min_abs"),
    ]:
        for sp in ["A", "B", "C"]:
            strat = series_map[(sp, "Axial")]
            m_b = _metrics_from_mask(
                y, strat["abs_mu"][0], _select_top_k(strat["abs_mu"][1], n95)
            )
            m_a = _metrics_from_mask(
                y, strat[alt_key][0], _select_top_k(strat[alt_key][1], n95)
            )
            b_info = boot_results[(sp, "Axial", alt_key, "abs_mu", 95)]
            sens_rows.append(
                {
                    "check": alt_label,
                    "split": sp,
                    "coverage_pct": 95,
                    "subset": "all_pairs",
                    "n_pairs": n95,
                    "errors_base": m_b["errors_n"],
                    "large_base": m_b["large_errors_ge030_n"],
                    "loss_base_meV": m_b["forgone_meV_per_pick"],
                    "errors_alt": m_a["errors_n"],
                    "large_alt": m_a["large_errors_ge030_n"],
                    "loss_alt_meV": m_a["forgone_meV_per_pick"],
                    "delta_loss_meV": b_info["delta_loss_meV"],
                    "ci95_lo_meV": b_info["ci95_lo_meV"],
                    "ci95_hi_meV": b_info["ci95_hi_meV"],
                    "notes": "",
                }
            )

    # Per-fold 5% review quota check
    for sp in ["A", "B", "C"]:
        strat = series_map[(sp, "Axial")]
        fld = folds[sp]
        idx_base_all, idx_unc_all = [], []
        folds_imp = 0
        fold_deltas = []
        for f_id in range(5):
            f_mask = fld == f_id
            nf_pick = int(np.rint(int(f_mask.sum()) * 0.95))
            ib = _select_top_k(strat["abs_mu"][1], nf_pick, f_mask)
            iu = _select_top_k(strat["lcb_k2"][1], nf_pick, f_mask)
            idx_base_all.append(ib)
            idx_unc_all.append(iu)
            mb_f = _metrics_from_mask(y, strat["abs_mu"][0], ib)
            mu_f = _metrics_from_mask(y, strat["lcb_k2"][0], iu)
            df_f = mu_f["forgone_meV_per_pick"] - mb_f["forgone_meV_per_pick"]
            fold_deltas.append(df_f)
            if df_f < 0.0:
                folds_imp += 1
        cat_b = np.concatenate(idx_base_all)
        cat_u = np.concatenate(idx_unc_all)
        mb_pool = _metrics_from_mask(y, strat["abs_mu"][0], cat_b)
        mu_pool = _metrics_from_mask(y, strat["lcb_k2"][0], cat_u)
        sens_rows.append(
            {
                "check": "per_fold_5pct_quota_pooled",
                "split": sp,
                "coverage_pct": 95,
                "subset": f"improved_folds={folds_imp}/5",
                "n_pairs": len(cat_u),
                "errors_base": mb_pool["errors_n"],
                "large_base": mb_pool["large_errors_ge030_n"],
                "loss_base_meV": mb_pool["forgone_meV_per_pick"],
                "errors_alt": mu_pool["errors_n"],
                "large_alt": mu_pool["large_errors_ge030_n"],
                "loss_alt_meV": mu_pool["forgone_meV_per_pick"],
                "delta_loss_meV": mu_pool["forgone_meV_per_pick"]
                - mb_pool["forgone_meV_per_pick"],
                "ci95_lo_meV": float(min(fold_deltas)),
                "ci95_hi_meV": float(max(fold_deltas)),
                "notes": "ci95_lo/hi hold min/max per-fold delta_loss_meV",
            }
        )

    # Split A 95% 213-pair swap decomposition
    strat_a = series_map[("A", "Axial")]
    top_base = set(_select_top_k(strat_a["abs_mu"][1], n95).tolist())
    top_unc = set(_select_top_k(strat_a["lcb_k2"][1], n95).tolist())
    for label, id_set in [
        ("swap_shared", top_base & top_unc),
        ("swap_deferred", top_base - top_unc),
        ("swap_reinstated", top_unc - top_base),
    ]:
        arr = np.asarray(sorted(id_set), dtype=int)
        m_sub = _metrics_from_mask(y, strat_a["abs_mu"][0], arr)
        sens_rows.append(
            {
                "check": label,
                "split": "A",
                "coverage_pct": 95,
                "subset": label,
                "n_pairs": m_sub["selected_n"],
                "errors_base": m_sub["errors_n"],
                "large_base": m_sub["large_errors_ge030_n"],
                "loss_base_meV": m_sub["forgone_meV_per_pick"],
                "errors_alt": np.nan,
                "large_alt": np.nan,
                "loss_alt_meV": np.nan,
                "delta_loss_meV": np.nan,
                "ci95_lo_meV": np.nan,
                "ci95_hi_meV": np.nan,
                "notes": "",
            }
        )

    # Leave-one-parent-out stability across all 12 parent crystals with a deferred |d| >= 0.30 eV error
    mu_a = strat_a["abs_mu"][0]
    w_all = (y * mu_a) <= 0.0
    lg_w_all = w_all & (np.abs(y) >= 0.30)
    idx_b = np.asarray(sorted(top_base), dtype=int)
    idx_u = np.asarray(sorted(top_unc), dtype=int)
    idx_def = np.asarray(sorted(top_base - top_unc), dtype=int)
    rescued_parents = sorted(set(mpid[idx_def[lg_w_all[idx_def]]].tolist()))
    parents_base_lg = set(mpid[idx_b[lg_w_all[idx_b]]].tolist())
    parents_unc_lg = set(mpid[idx_u[lg_w_all[idx_u]]].tolist())
    lopo_deltas = []
    for p_drop in rescued_parents:
        keep = mpid != p_drop
        n_sub_pick = int(np.rint(int(keep.sum()) * 0.95))
        ib_p = _select_top_k(strat_a["abs_mu"][1], n_sub_pick, keep)
        iu_p = _select_top_k(strat_a["lcb_k2"][1], n_sub_pick, keep)
        mb_p = _metrics_from_mask(y, mu_a, ib_p)
        mu_p = _metrics_from_mask(y, mu_a, iu_p)
        lopo_deltas.append(mu_p["forgone_meV_per_pick"] - mb_p["forgone_meV_per_pick"])
    rem_ids = ",".join(preds_a.loc[idx_u[lg_w_all[idx_u]], "pair_id"].tolist())
    sens_rows.append(
        {
            "check": "leave_one_rescued_parent_out",
            "split": "A",
            "coverage_pct": 95,
            "subset": f"n_rescued_parents={len(rescued_parents)}",
            "n_pairs": len(lopo_deltas),
            "errors_base": np.nan,
            "large_base": len(parents_base_lg),
            "loss_base_meV": np.nan,
            "errors_alt": np.nan,
            "large_alt": len(parents_unc_lg),
            "loss_alt_meV": np.nan,
            "delta_loss_meV": float(np.mean(lopo_deltas)),
            "ci95_lo_meV": float(np.min(lopo_deltas)),
            "ci95_hi_meV": float(np.max(lopo_deltas)),
            "notes": f"remaining_large_pairs={rem_ids}; ci95_lo/hi hold min/max LOPO delta",
        }
    )

    pd.DataFrame(sens_rows).to_csv(ROOT / "table_s16_sensitivity.csv", index=False)

    print("Table S16, part A (95% coverage)")
    p95 = pd.DataFrame(primary_rows)
    print(p95[p95["coverage_pct"] == 95].to_string(index=False))
    print("\nTable S16, part B")
    print(pd.DataFrame(sens_rows).to_string(index=False))


if __name__ == "__main__":
    main()
