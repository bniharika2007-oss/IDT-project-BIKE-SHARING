# IDT Project — Bike Sharing Demand Planner

A browser-based daily bike rental demand estimator built with multiple linear regression on the BoomBikes daily dataset (2018–2019).

## Run locally
Serve this directory with a static web server, for example:

```bash
python -m http.server 8000
```

Open http://localhost:8000. The page loads `model.json` beside `index.html`.

## Model
- 730 daily observations
- Multiple linear regression with standardized numeric inputs and one-hot encoded categorical features
- 80/20 train-test split, random state 42
- Test R²: 0.852
- Test MAE: about 554 rentals
- Test RMSE: about 713 rentals

`train_model.py` documents the training pipeline. Put the original dataset at `data/day.csv` to reproduce the fit.

## Deployment
This is a static site and needs no build step.