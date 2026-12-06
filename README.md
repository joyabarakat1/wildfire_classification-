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

Adding coordinates improved test macro-F1 by **0.188** using unrounded scores, exceeding the 0.03 goal. The location model found 203 more Natural fires and produced 2,386 fewer false alarms. A paired bootstrap over the 36 test months gave a 95% interval of +0.100 to +0.265 for the macro-F1 gain. Its Natural recall was 42.8% south of 37°N and 85.8% farther north (including 37°N).

![Training and validation loss by epoch for four weighted MLP architectures](results/final/learning_curves.png)

Each panel compares training and validation on the same unweighted log-loss scale. All four location networks trained with a weighted objective for 150 epochs. Both curves fluctuated late in training, so the rise in validation loss alone does not establish overfitting.

[Validation comparison](results/final/validation.csv) · [Final test and regional counts](results/final/test.csv) · [Per-epoch losses](results/final/learning_curves.csv) · [All final experiment files](results/final/)

[Monthly errors](results/final/monthly_errors.csv) · [Regional errors](results/final/regional_errors.csv) · [Month bootstrap](results/final/month_bootstrap.csv)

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

Replace the example path with your extracted database path. These commands regenerate outputs, so choose other output folders if you want to preserve existing results. No GPU is needed.

To reproduce the final neural-network experiment, put the SQLite file in the repository root and run the following commands from that folder:

```bash
python code/final_architecture.py
python code/test_errors.py --database FPA_FOD_20221014.sqlite --frozen results/final/frozen --output outputs/checks
```

The first command fits the networks. The second uses the archived weights to reproduce the monthly counts, regional comparisons, and uncertainty interval without retraining. For the initial weighting and undersampling comparison, run `python code/prepare_sample.py` followed by `python code/train_four_mlps.py`.

## Limitations

Reported causes may contain errors, and excluding unknown causes can introduce bias. Geographic patterns may partly reflect agency reporting practices. Class proportions change over time, so validation performance may not transfer to test. Results cannot assign responsibility for an individual fire.


## Report calculations

| Result | Files |
|---|---|
| Filtering and splits | [Data audit](results/data_audit.json), [split counts](results/split_statistics.csv) |
| Baselines and seasonal recall | [Logistic results](results/baseline_metrics.csv), [forest results](results/forest_validation.csv), [forest error groups](results/forest_validation_errors.csv) |
| Coordinate ablations | [Training script](code/coordinate_ablations.py), [validation scores](results/final/ablations.csv) |
| Neural-network selection and Figure 1 | [Initial networks](results/final/mlp_validation_all_cutoffs.csv), [architecture results](results/final/validation.csv), [epoch losses](results/final/learning_curves.csv), [figure](figures/final_learning_curve.pdf) |
| Held-out scores and Figure 2 | [Confusion matrices](results/final/test.csv), [monthly counts](results/final/monthly_errors.csv), [latitude checks](results/final/regional_errors.csv), [map](figures/test_natural_locations.pdf) |
| Uncertainty | [Bootstrap interval](results/final/month_bootstrap.csv), [calculation](code/test_errors.py) |

The confusion matrices list Natural first and Human second. Rows are recorded labels and columns are predictions.

To check the ablations and regenerate the plotted data on the original splits:

~~~bash
python code/coordinate_ablations.py --database FPA_FOD_20221014.sqlite --output outputs/ablations.csv
python code/plot_report_figures.py --database FPA_FOD_20221014.sqlite --results results/final --output outputs/figures
~~~
