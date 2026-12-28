# Road Accident Severity Prediction

Predicting road accident severity (Slight / Serious / Fatal) under severe class imbalance, with leakage-safe evaluation.

## Data
- 12,316 records covering 6,095 accidents
- Class imbalance: Slight 84.6%, Serious 14.2%, Fatal 1.3%

## Approach
- Preprocessing inside pipelines fitted on training data only: median imputation/scaling and Missing-category one-hot encoding for 21 categorical features
- Compared 5 models with 5-fold cross-validation and GridSearchCV, selecting by **macro-F1**
- Demonstrated that a random row split leaks: 76.3% of test rows share accidents with training
- Reported **accident-level group-split** results instead

## Results (group split)
- Class-balanced Random Forest: **macro-F1 0.395**, balanced accuracy **0.780**
- Majority baseline macro-F1: 0.305

## Notebooks
1. `01-preprocessing.ipynb` — data preprocessing
2. `02-analysis.ipynb` — exploratory analysis
3. `03-modeling.ipynb` — model comparison and evaluation

## Tech stack
Python, pandas, NumPy, machine learning classification, cross-validation
