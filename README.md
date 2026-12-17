# DipoleSurfNet

Screening data and analysis for *Predicting Work-Function Differences between Opposite Terminations of Crystal Slabs*.

Given two terminations of a slab, which face has the higher work function? The sign of the predicted difference determines the choice. Its magnitude determines which pairs to set aside for review. Each incorrect choice costs the absolute PBE work-function difference for that pair.

## Reproduce the screening results

Use Python 3.12 in a clean environment. Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python verify.py
python recompute.py
```

The first check validates the file digests, slab identifiers, parent-crystal splits, pair differences, thresholds and coverage quotas. The second rebuilds the screening tables and bootstrap distributions in a temporary directory and compares them with the archived results. Both run on a CPU. Run Python with assertions enabled.

## Opposite terminations

The geometric registration retains 10,921 pairs from 3,475 parent crystals at a maximum site residual of 0.01 Å. The three-run mean absolute error in the difference is 85.65 meV for DipoleSurfNet-Axial and 94.22 meV for the force-free FIRE-GNN implementation.

At a predicted gap threshold of 0.10 eV, Axial sets aside 5.96% of the pairs. These account for 68.3% of the ordering errors and 58.1% of the work function forgone. See [threshold metrics](metrics_010.csv) for the paired comparisons and pointwise intervals.

## Where to start

| Question | Inputs or results |
|---|---|
| Which structures form a pair? | [Registration](registration.csv.gz) and [pair predictions](predictions.csv.gz) |
| What happens at fixed thresholds or equal coverage? | [Error rates](summary.csv) and [work function forgone](forgone_summary.csv) |
| Does disagreement among training runs help prioritize review? | [Table S16](table_s16_primary.csv) and [sensitivity checks](table_s16_sensitivity.csv) |
| Which mistakes recur in all three runs? | [Consistent errors](consistent_mistakes_audit.csv) |

[Reproduction notes](REPRODUCE.md) describe the scripts and conventions. [Sources and terms](SOURCES.md) identify upstream datasets and restrictions. The starting point is the set of out-of-fold predictions. Training, model weights and DFT inputs are outside this archive.
