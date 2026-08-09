# NYC Taxi Fare Prediction

Predicting the total fare amount for NYC taxi rides using regression models trained on trip, timestamp, and location features.

## Problem Statement

Given trip-level taxi data (pickup/dropoff times, locations, distance, passenger count, rate code, payment type, etc.), predict `total_amount` — the total amount paid by the traveler for the ride. Evaluated using **R² score** between predicted and observed fare.

## Dataset

- `train.csv` — training set (10,000 rows, 17 columns, includes `total_amount`)
- `test.csv` — test set (features only, target to be predicted)
- `sample_submission.csv` — submission format

**Key features:** `VendorID`, `tpep_pickup_datetime`/`tpep_dropoff_datetime`, `passenger_count`, `trip_distance`, `RatecodeID`, `store_and_fwd_flag`, `PULocationID`/`DOLocationID`, `payment_type`, plus fare component columns (`extra`, `tip_amount`, `tolls_amount`, `improvement_surcharge`, `congestion_surcharge`, `Airport_fee`).

## Approach

**EDA & Data Quality**

**Feature Engineering**

**Preprocessing**

**Modeling**
- Compared 8 models: Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, SVR, SGD Regressor
- Tuned top 3 (Random Forest, Gradient Boosting, Decision Tree) using `RandomizedSearchCV`

## Result

Evaluation | Metric | R² score (higher the better)

## Key Insight

Tree-based ensembles (Decision Tree, Random Forest, Gradient Boosting) substantially outperformed linear models (Linear/Ridge/Lasso Regression, SGD) even before tuning — R² jumped from ~0.83 to ~0.91+ — confirming non-linear relationships between trip features and fare. Hyperparameter tuning pushed the best model's R² to 0.9257, with engineered time-based features (trip duration, pickup hour/weekday) adding meaningful predictive signal beyond raw distance and fare components.

**Stack:** Python, pandas, scikit-learn, matplotlib, seaborn
