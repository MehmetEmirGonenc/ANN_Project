# Next-Day Rain Prediction in Australia: Progress Version (Week 11)

COM4573 Artificial Neural Networks, Ankara University, Fall 2026–2027.
Student: 22290044.

This is the code as it stood for the **Week 11 progress report**
(`docs/Progress Report (Week 11).docx`). The final version, with the
robustness check, report and poster figures, is in the separate
`rain-prediction-final` package.

## Task

Predict **RainTomorrow** (rain ≥ 1 mm the next day, Yes/No) at an Australian
weather station from that day's observations. Two MLP configurations are
compared with Logistic Regression, Random Forest and two baselines, all on
the same chronological train/validation/test split.

## How to run

```
pip install -r requirements.txt
# put weatherAUS.csv in data/ (see data/README.md)
python run_experiment.py
```

The run takes about 1.5 minutes on a CPU and writes all tables and figures to
`results/`. All settings (seed 42, split fractions, epochs, grids) are in
`src/config.py`.

## Code

| File | Purpose |
|---|---|
| `src/config.py` | Paths, seed, split fractions, feature lists, hyperparameters |
| `src/data.py` | Loading, feature engineering, chronological split, preprocessing fitted on training data only, class weights |
| `src/models.py` | MLP-A, MLP-B, MLP-C, Logistic Regression, Random Forest, persistence and majority baselines |
| `src/evaluate.py` | Metrics, threshold tuning on validation, figures |
| `run_experiment.py` | Runs everything and writes `results/` |

## Method in brief

- **Split:** by date, no shuffling. Train 99,499 days (2007-11 to 2015-01),
  validation 21,341 (2015-01 to 2016-04), test 21,353 (2016-04 to 2017-06).
- **Preprocessing (fitted on train only):** median imputation and
  standardisation, missing-value flags for Sunshine, Evaporation and Cloud,
  wind direction and month as sine/cosine, Location one-hot. 81 features.
- **Class imbalance:** weights `n / (2·n_class)` from the training labels
  (0.646 dry, 2.217 rain), used by every learned model and by the validation loss.
- **Models:**
  - **MLP-A:** Dense 32 ReLU → sigmoid.
  - **MLP-B:** Dense 64 → Dropout 0.3 → Dense 32 → Dropout 0.3 → sigmoid.
  - **MLP-C:** MLP-B without Location.
  - **Logistic Regression** (C tuned) and **Random Forest** (200 trees, leaf size tuned).
  - **Baselines:** persistence ("tomorrow = today") and majority class.
- **Training:** Adam 1e-3, batch 256, early stopping on validation loss (patience 8).
- **Threshold:** the one that maximises validation macro-F1, applied to test.

## Results at this stage (test set, single run, seed 42)

| Model | ROC-AUC | PR-AUC | Macro-F1 | Rain recall | Rain precision |
|---|---|---|---|---|---|
| MLP-A | 0.888 | 0.754 | 0.781 | 0.727 | 0.629 |
| **MLP-B** | **0.888** | **0.756** | **0.784** | 0.721 | 0.638 |
| MLP-C (no Location) | 0.875 | 0.725 | 0.772 | 0.693 | 0.626 |
| Logistic Regression | 0.858 | 0.691 | 0.758 | 0.656 | 0.614 |
| Random Forest | 0.872 | 0.719 | 0.773 | 0.657 | 0.651 |
| Persistence | – | – | 0.640 | 0.447 | 0.453 |
| Majority | – | – | 0.433 | 0.000 | – |

## Open at this stage

- Results come from one random seed.
- Final report and poster figures not yet produced.

## Limitations

- **Missing data:** heavy missingness in Sunshine, Evaporation and Cloud (never recorded at 12–19 stations).
- **Same-day inputs only:** no previous days, neighbouring stations, radar or satellite data.
- **Same stations:** testing is on later years at the same stations, so generalisation to new locations is not shown.
- **Overlapping timing:** Rainfall in this dataset is the 24 h to 9am, so RainTomorrow covers 9am today to 9am tomorrow. The 3pm readings, Sunshine and maximum gust overlap the start of that period.
