# Heavy Equipment Selling Price Prediction

Predicting the resale price of heavy industrial machinery using classical ML regression models, based on transaction, specification, and usage data from a global equipment marketplace.

## Problem Statement

Given operational, transactional, and technical data on heavy machinery sales, predict the final sale price (`TargetValue`) of each transaction. 
Evaluated using **RMSLE** (Root Mean Squared Logarithmic Error) between predicted and actual price.

## Dataset

- `train.csv` — training set (50 columns, includes target)
- `test.csv` — test set (49 columns)
- `sample_submission.csv` — submission format
- `metaData.csv` — supplemental feature information

Key feature groups: transaction metadata, technical/mechanical specifications, operational attributes (usage hours, manufacture year), and geographic region.

## Result

| Evaluation Metric | RMSLE |

## Key Insight

Ensemble tree-based models substantially outperformed linear baselines, confirming non-linear relationships between machine specifications/usage and sale price — with inventory category and asset usage intensity emerging as the strongest price drivers.


**Stack:** Python, pandas, scikit-learn, XGBoost, LightGBM, matplotlib, seaborn
