# Mushroom Edibility Classification

Predicting whether a wild mushroom is Edible or Poisonous based on physical traits, using classical ML classification models.

## Problem Statement

Given morphological features of a mushroom (cap shape, gill color, odor, habitat, etc.), predict `class` — Edible (e) or Poisonous (p). Evaluated using **Accuracy Score** between predicted and observed class.

## Dataset

- `train.csv` — training set (7,000 rows, 26 columns, includes `class`)
- `test.csv` — test set (1,124 rows, 25 columns)
- `sample_submission.csv` — submission format
- Full dataset: 8,124 samples, 24 features, binary target

**Key features:** `cap-shape`, `cap-surface`, `cap-color`, `bruises`, `odor`, `gill-attachment`/`gill-spacing`/`gill-size`/`gill-color`, `stalk-shape`/`stalk-root`, `veil-type`/`veil-color`, `ring-type`, `spore-print-color`, `population`, `habitat`, plus two numerical features (`number_of_bruises`, `ring-number`).

## Approach

**EDA & Data Quality**

**Preprocessing**

**Modeling**

## Result

| Evaluation Metric | Accuracy |

## Key Insight

This dataset is highly separable — six of seven models achieved perfect cross-validated accuracy even before tuning, reflecting how strongly features like `odor` predict edibility. With accuracy at ceiling across most models, the deciding factor for final model selection became computational efficiency rather than raw performance, leading to LightGBM being chosen over Random Forest and XGBoost.

**Stack:** Python, pandas, scikit-learn, LightGBM, XGBoost, matplotlib, seaborn
