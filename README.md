# Bike Sharing Demand

Machine learning project for predicting the total number of daily bicycle rentals (`cnt`) using calendar and weather features.

## Dataset

- [Bike Sharing Dataset on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset)
- `data/raw/day.csv`: 731 daily observations and 16 original columns.
- `casual` and `registered` are removed because their sum equals the target.
- The existing preprocessing also removes `instant`, `dteday` and `atemp`, and creates 28 features using one-hot encoding.

## Repository structure

- `src/preprocess.py` — data validation, encoding and splitting
- `data/processed/` — original random 80/20 split
- `notebooks/01_eda_misak.ipynb` — original exploratory data analysis
- `notebooks/01_eda_misak_updated.ipynb` — revised EDA (run before replacing the original)
- `notebooks/02_linear_poly_ashot.ipynb` — linear and polynomial regression
- `notebooks/03_rf_garnik.ipynb` — Random Forest baseline and tuning
- `results/` — model metrics
- `docs/log.md` — project history and decisions

## Setup

From the repository root:

```bash
python -m pip install -r requirements.txt
python src/preprocess.py
jupyter notebook
```

The regression notebook currently expects the four processed CSV files in Google Colab's `/content` directory. The Random Forest notebook expects to run from the notebooks directory. The notebooks have not yet been standardized.

## Additional chronological experiment

```bash
python src/preprocess.py --split chronological
```

This saves a separate 80/20 split in `data/processed_chronological/` in date order, leaving the original random split unchanged. Train new models on this split and use time-aware cross-validation before reporting chronological test metrics. These metrics have not yet been measured.

## Existing results (random split)

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Linear Regression | 584.45 | 798.29 | 0.8411 |
| Polynomial Degree 3 (team choice) | 496.75 | 690.42 | 0.8811 |
| Random Forest | 462.11 | 710.96 | 0.8739 |
| Tuned Random Forest | 469.62 | 719.39 | 0.8709 |

Sources: `results/linear_poly_metrics.csv`, `results/random_forest_metrics.csv` and `docs/log.md`.

Degree 6 achieved the lowest polynomial CV RMSE (704.35); Degree 3 (707.70) was chosen for simplicity and similar validation performance. Degree 5 achieved the lowest observed test RMSE among all degrees (688.38), but the test set was already examined during exploratory selection. Random Forest baseline achieved the lowest test MAE. The final test results on this split are not a fully independent estimate.

## Limitations

- The existing results use a random split of historical daily observations.
- The test set was previously examined during exploratory model comparison.
- The models have not yet been evaluated on the new chronological split.
- The regression notebook's selected-model output still needs to be aligned with the team's Degree 3 decision.
