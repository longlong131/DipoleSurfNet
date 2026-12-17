"""Register two oriented structure records without reading their target values.
Usage: python register.py WF-CE_database_58332.json registration.csv.gz new_registration.csv
The candidate table supplies pair_id, dedup_id_A and dedup_id_B.
"""

import gzip
import itertools
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def read(t):
    M = np.array(json.loads(t.split("'matrix': ", 1)[1].split("]],", 1)[0] + "]]"))
    f = np.fromstring(",".join(re.findall(r"'abc': \[([^\]]+)\]", t)), sep=",").reshape(-1, 3)
    el = np.array(re.findall(r"'element': '([^']+)'", t))
    assert len(f) == len(el) > 0
    z = f[:, 2] % 1
    zs = np.sort(z)
    start = zs[(np.argmax(np.diff(np.r_[zs, zs[0] + 1])) + 1) % len(z)]
    f[:, 2] = (z - start + 0.05) % 1
    ab = M[:2]
    G = ab @ ab.T
    n = np.cross(*ab)
    n = n / np.linalg.norm(n)
    if n @ M[2] < 0:
        n = -n
    xyz = f @ M
    h = xyz @ n
    h -= (h.min() + h.max()) * 0.5
    uv = (xyz @ ab.T @ np.linalg.inv(G)) % 1
    pos = uv @ ab + h[:, None] * n
    imgs = (pos[None, :, :] + (shifts @ ab)[:, None, :]).reshape(-1, 3)
    d = cKDTree(imgs).query(pos, k=2)[0][:, 1]
    assert d.max() < 2 * np.linalg.eigvalsh(G)[0] ** 0.5
    return el, uv, h, G, d.min()


shifts = np.array(list(itertools.product(range(-2, 3), repeat=2)))


def score(A, B):
    el, u, h, G, da = A
    eb, v, k, H, db = B
    if abs(da - db) > 0.1000001:
        return np.nan, "distance"
    anchor = np.argmax(abs(h))
    choices = np.flatnonzero((eb == el[anchor]) & (abs(k + h[anchor]) <= 0.05))
    if not len(choices):
        return np.nan, "height"
    # A row r of an integer basis transformation satisfies r H r^T = G_ii.
    limit = int(np.ceil(np.sqrt((G.diagonal().max() + 1e-6) / np.linalg.eigvalsh(H)[0])))
    r = np.array(list(itertools.product(range(-limit, limit + 1), repeat=2)))
    d = np.einsum("ij,jk,ik->i", r, H, r)
    rows = [r[np.abs(d - x) < 1e-6] for x in G.diagonal()]
    fixed = (el[:, None] != eb[None, :]) * 1e6 + (h[:, None] + k[None, :]) ** 2
    best = 1e10
    code = "unmatched"
    for r1, r2 in itertools.product(*rows):
        U = np.array([r1, r2])
        if abs(r1[0] * r2[1] - r1[1] * r2[0]) != 1 or np.max(abs(U @ H @ U.T - G)) >= 1e-6:
            continue
        uv = u @ U
        for j in choices:
            delta = uv[:, None, :] + (v[j] - uv[anchor]) - v[None, :, :]
            delta -= np.rint(delta)
            cost = fixed + np.einsum("abi,ij,abj->ab", delta, H, delta)
            ids = cost.argmin(axis=1)
            if np.unique(ids).size != len(el):
                continue
            mx = cost[np.arange(len(el)), ids].max() ** 0.5
            if mx < best:
                best = mx
                code = " ".join(map(str, U.ravel()))
            if best < 1e-8:
                return best, code
    return (best if best < 1 else np.nan), code


if __name__ == "__main__":
    opener = gzip.open if sys.argv[1].endswith(".gz") else open
    with opener(sys.argv[1], "rt", encoding="utf8") as f:
        raw = json.load(f)

    def structure(k):
        if isinstance(raw, list):
            return raw[int(re.search(r"(?:raw|m)([0-9]+)$", k)[1])]["slab"]
        return raw[k]

    df = pd.read_csv(sys.argv[2], usecols=["pair_id", "dedup_id_A", "dedup_id_B"])
    records = []
    for a, b in zip(df.dedup_id_A, df.dedup_id_B):
        A, B = read(structure(a)), read(structure(b))
        mx, code = score(A, B)
        records.append([mx, code, A[-1], B[-1]])
    df[["max_residual_A", "map", "min_A", "min_B"]] = pd.DataFrame(records)
    for tol in (1e-5, 0.01, 0.05):
        print(tol, (df.max_residual_A <= tol).sum())
    df["registered"] = df.max_residual_A <= 0.01
    df.to_csv(sys.argv[3], index=False)
