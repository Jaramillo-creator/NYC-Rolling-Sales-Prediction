# NYC Rolling Sales Prediction

End-to-end machine learning pipeline and diagnostics for predicting New York City property transaction prices (`SALE PRICE`) from `nyc-rolling-sales.csv`, including data cleaning, leakage-safe preprocessing, domain feature engineering, log-space evaluation, and a rewritten modeling workflow.

## Overview

- **Raw dataset:** 84,548 rows × 22 columns (`nyc-rolling-sales.csv`)
- **Filtered modeling set:** 58,465 rows (`SALE PRICE >= $10,000`, median `$640,000`)
- **Target handling:** `TransformedTargetRegressor` with `np.log1p` / `np.expm1` to manage extreme right skew
- **Slide deck palette:** `#ffffff` (background), `#ef5f18` (accent), `#261a66` (primary)

## Baseline Benchmark Results

From the original notebook benchmark (`test_size=0.2`, `random_state=42`, dollar-scale metrics after `expm1`):

| Model | Train R² | Test R² | Test MAE ($) | Test RMSE ($) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Median) | — | -0.0102 | $1,161,887 | $8,976,470 |
| LinearRegression | 0.5763 | 0.2451 | $876,791 | $7,759,928 |
| DecisionTree (max_depth=8) | 0.0980 | 0.1683 | $878,987 | $8,144,872 |
| RandomForest (n=50) | 0.1923 | 0.3491 | $771,874 | $7,205,209 |

## Key Findings & Caveats

- **Outlier sensitivity:** Mega-transfers (e.g., ~$173M–$652M records in the test set) heavily skew MAE, RMSE, and dollar-scale R².
- **High-cardinality overfitting:** Unregularized `LinearRegression` showed a sharp train/test R² gap (`0.5763` vs. `0.2451`) due to one-hot encoded location/building categories.
- **Sentinel values:** `YEAR BUILT == 0` and zeroed/missing square footage act as missing-data sentinels rather than literal values.
- **Temporal signal:** Dropping `SALE DATE` without retaining controlled time/holdout checks can mask multi-year appreciation or regime shifts.

## Feature Engineering & Pipeline Upgrades

The rewritten pipeline (`nyc_sales_pipeline.py`) adds:

1. **Sentinel & missingness handling:** Maps `YEAR BUILT <= 1600` to `NaN` and adds explicit `MISSING_*` indicator flags for square footage and build year.
2. **Area & density ratios:** `LOG_LAND_SQFT`, `LOG_GROSS_SQFT`, `SQFT_RATIO_GROSS_TO_LAND`, `GROSS_SQFT_PER_UNIT`, `RES_UNIT_SHARE`, `IS_MULTI_UNIT`, and `IS_COMMERCIAL_HEAVY`.
3. **Age & seasonality:** `BUILDING_AGE` (clipped), `BUILDING_DECADE`, and cyclical `MONTH_SIN` / `MONTH_COS` encodings.
4. **Interactions:** `BOROUGH_TAX_CLASS` combined categorical feature and normalized `NEIGHBORHOOD` labels.
5. **Dual-space evaluation:** Tracks both dollar metrics (`MAE`, `MedAE`, `RMSE`, `R²`) and log-space metrics (`RMSLE`, `Log MAE`, `Log R²`).
6. **Stronger models:** Replaces `LinearRegression` with `Ridge`, scales `RandomForestRegressor`, and adds `HistGradientBoostingRegressor`.

## Quick Start

```bash
pip install numpy pandas scikit-learn

```bash
from nyc_sales_pipeline import run_pipeline

results, models, (X_test, y_test) = run_pipeline("nyc-rolling-sales.csv")
print(results.to_string(index=False))

