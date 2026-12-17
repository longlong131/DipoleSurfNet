"""Check the archive and recompute pair-level selection counts."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run without -O to enable the checks.")
for line in (base / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    digest, name = line.split("  ", 1)
    with (base / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")


def table(f):
    return pd.read_csv(base / f)


a = table("slab.csv.gz").set_index("dedup_id")
p = table("predictions.csv.gz")
g = table("registration.csv.gz")
assert (
    a.index.is_unique
    and len(a) == 56351
    and a.fp_cluster_size.sum() == 58332
    and a.groupby("mpid").A_mpid.nunique().max() == 1
)
assert (
    p.pair_id.is_unique
    and g.pair_id.is_unique
    and set(p.pair_id) == set(g.pair_id[g.max_residual_A <= 0.01])
)
assert p.mpid.nunique() == 3475 and p.fold.equals(p.dedup_id_A.map(a.A_mpid))
for x in [p.dedup_id_A, p.dedup_id_B]:
    assert p.mpid.equals(x.map(a.mpid))
r = table("runs.csv")
for m in ["Axial", "FIRE"]:
    for seed in (42, 123, 2025):
        col = m + str(seed)
        for target, z in [(col, col), ("delta_WF_true", "WF")]:
            np.testing.assert_allclose(
                p[target], p.dedup_id_A.map(a[z]) - p.dedup_id_B.map(a[z]), atol=2e-6
            )
        err = p[col] * p.delta_WF_true <= 0
        order = (
            p.assign(q=abs(p[col])).sort_values(["q", "pair_id"], ascending=[False, True]).index
        )
        for row in r[(r.model == m) & (r.seed == seed)].itertuples():
            if row.mode == "reference":
                continue
            ids = (
                p.index[abs(p[col]) >= float(row.level)]
                if row.mode == "threshold"
                else order[: round(len(p) * float(row.level) / 100)]
            )
            assert len(ids) == row.selected_n and err.loc[ids].sum() == row.wrong_n
        print(
            col,
            "record and contrast MAE in eV",
            abs(a[col] - a.WF).mean(),
            abs(p[col] - p.delta_WF_true).mean(),
        )
print("Verified all thresholds and quotas.")
