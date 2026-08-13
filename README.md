# Student Performance — EDA & Baseline Regression

A first end-to-end supervised learning project: explore a dataset, check assumptions, fit a baseline model, and report performance honestly against a naive benchmark.

## What this covers

- Descriptive statistics and missing-value checks with `pandas`
- Correlation analysis and scatter plots against the target
- A proper train/test split — no evaluating on data the model has seen
- Comparison against a mean-prediction baseline, so R² has context

## Run it

```bash
pip install -r requirements.txt
python src/analysis.py
```

The dataset is generated on first run (`data/students.csv`) so the repo is reproducible without external downloads. Swap in a real CSV with the same columns and everything still works.

## Results

| Metric | Value |
|---|---|
| R² (held-out) | 0.655 |
| MAE (held-out) | 4.54 points |
| Baseline MAE (predict the mean) | 8.40 points |

The model roughly halves the error of always predicting the mean. Study hours (r = 0.62) and prior score (r = 0.60) carry most of the signal; attendance and sleep contribute little once those are accounted for.

## What I'd do next

- Add polynomial and interaction terms to test for non-linearity
- Regularise with Ridge/Lasso and tune α by cross-validation
- Check residual plots for heteroscedasticity rather than trusting R² alone

## Structure

```
├── src/analysis.py      # EDA + model, runnable end to end
├── data/students.csv    # generated on first run
├── figures/             # saved plots
└── requirements.txt
```
