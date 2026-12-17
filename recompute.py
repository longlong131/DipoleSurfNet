"""Rebuild published tables in a temporary directory and compare with the archive."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STEPS = (
    "screen.py",
    "forgone_wf_analysis.py",
    "tau010_tail_metrics.py",
    "uncertainty_ranking_analysis.py",
    "verify_forgone_wf.py",
    "curves.py",
)
OUTPUTS = (
    "summary.csv",
    "runs.csv",
    "bootstrap.npz",
    "forgone_summary.csv",
    "forgone_runs.csv",
    "forgone_bootstrap.npz",
    "consistent_mistakes_audit.csv",
    "metrics_010.csv",
    "table_s16_primary.csv",
    "table_s16_sensitivity.csv",
    "forgone_audit_checks.json",
)


def compare(expected, actual):
    if expected.suffix == ".npz":
        with np.load(expected) as a, np.load(actual) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                if a[key].dtype.kind in "fiu":
                    np.testing.assert_allclose(
                        a[key], b[key], rtol=1e-9, atol=1e-10, equal_nan=True
                    )
                else:
                    np.testing.assert_array_equal(a[key], b[key])
    elif expected.suffix == ".csv":
        pd.testing.assert_frame_equal(
            pd.read_csv(expected), pd.read_csv(actual), check_exact=False, atol=1e-10, rtol=1e-9
        )
    else:
        import json

        assert json.loads(actual.read_text(encoding="utf-8")) == json.loads(
            expected.read_text(encoding="utf-8")
        )


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks.")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for path in ROOT.iterdir():
            if path.is_file() and path.name not in OUTPUTS:
                shutil.copyfile(path, work / path.name)
        for script in STEPS:
            print(f"Running {script}", flush=True)
            subprocess.run(
                [sys.executable, script],
                cwd=work,
                check=True,
                env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1"},
            )
        for filename in OUTPUTS:
            compare(ROOT / filename, work / filename)
            print("Matched", filename)
        for stem in ("bins", "risk", "detail"):
            for ext in ("png", "pdf", "svg"):
                assert (work / "panels" / f"{stem}.{ext}").stat().st_size > 0
        print("All screening outputs matched.")


if __name__ == "__main__":
    main()
