# Can Location and Season Help Identify Wildfire Causes?

This project tests whether location improves classification of recorded California wildfire causes (Human or Natural), compared with discovery month and weekday alone. It does not predict whether a wildfire will occur.

## Dataset

Karen C. Short's FPA FOD, sixth edition (1992-2020), US Forest Service. DOI: https://doi.org/10.2737/RDS-2013-0009.6

[Download the SQLite archive](https://www.datalumos.org/datalumos/project/249023/version/V2/view) and extract `FPA_FOD_20221014.sqlite`. The raw database is not included. Cleaning retains 213,463 California records with known broad cause.

## Final results

Class-weighted neural networks trained on 1992–2014 fires were selected on 2015–2017 validation records. The selected architecture had three ReLU layers (8, 4 and 2 units). Its calendar-only and calendar-plus-location versions were frozen before evaluation on 15,248 test fires from 2018–2020.

| Test measure | Calendar only | Calendar + location |
|---|---:|---:|
| Macro-F1 | 0.565 | 0.752 |
| Accuracy | 71.4% | 88.4% |
| Natural precision | 20.3% | 44.7% |
| Natural recall | 65.6% | 79.2% |

Adding coordinates improved test macro-F1 by **0.188** using unrounded scores, exceeding the 0.03 goal. The location model identified 1,180 of 1,490 Natural fires. Its Natural recall was 42.8% south of 37°N and 85.8% farther north (including 37°N).

![Training and validation loss by epoch for four weighted MLP architectures](results/final/learning_curves.png)

Each panel compares training and validation on the same unweighted log-loss scale. All four location networks trained with a weighted objective for 150 epochs. Both curves fluctuated late in training, so the rise in validation loss alone does not establish overfitting.

[Validation comparison](results/final/validation.csv) · [Final test and regional counts](results/final/test.csv) · [Per-epoch losses](results/final/learning_curves.csv) · [All final experiment files](results/final/)

## Files

- `code/`: loading, figures, baseline models, and dependencies.
- `results/`: reproduced metrics, weights, optimization histories, and data checks.
- `figures/`: exploration plots.

Keep the code files together. `baseline.py` contains the shared loader and a separate optional scikit-learn workflow; it is not the source of reported NumPy results.

## Setup and running

Use Python 3.11 or newer. From the repository root:

```bash
python -m pip install -r code/requirements.txt
python code/make_figures.py --database "C:/path/to/FPA_FOD_20221014.sqlite" --output figures
python code/train_numpy_baselines.py --database "C:/path/to/FPA_FOD_20221014.sqlite" --output results
```

Replace the example path with your extracted database path. These commands regenerate outputs, so choose other output folders if you want to preserve existing results. No GPU is needed. Scikit-learn and matplotlib are optional dependencies only for running `baseline.py` directly.

## Limitations

Reported causes may contain errors, and excluding unknown causes can introduce bias. Geographic patterns may partly reflect agency reporting practices. Class proportions change over time, so validation performance may not transfer to test. Results cannot assign responsibility for an individual fire.

