"""Metrics, cross-validation, uncertainty and interpretation."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from src.data import SEED

# De Cock (2011) advises dropping sales above this living area: a few are
# partial sales whose price does not reflect the house.
MAX_TRAIN_AREA = 4000
N_FOLDS = 5


def median_ape(y_true, y_pred) -> float:
    """Median absolute percentage error, in percent."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.median(np.abs(y_pred - y_true) / y_true) * 100)


METRICS = {
    "mae": mean_absolute_error,
    "rmse": root_mean_squared_error,
    "r2": r2_score,
    "median_ape": median_ape,
}


def score(y_true, y_pred) -> dict:
    return {name: float(fn(y_true, y_pred)) for name, fn in METRICS.items()}


class NeighbourhoodMedian(RegressorMixin, BaseEstimator):
    """Baseline: the median training price in the house's neighbourhood."""

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.overall_ = y.median()
        self.medians_ = y.groupby(X["Neighborhood"]).median()
        return self

    def predict(self, X):
        return X["Neighborhood"].map(self.medians_).fillna(self.overall_).to_numpy()


def fit_on_training_rows(model, X, y, drop_large=True):
    """Fit a fresh copy. The area rule touches training rows only."""
    if drop_large:
        keep = ~(X["Gr Liv Area"] > MAX_TRAIN_AREA)
        X, y = X[keep], y[keep]
    return clone(model).fit(X, y)


def cross_validate(model, X, y, drop_large=True):
    """K-fold CV. Validation folds always keep every house.

    Returns per-fold metrics and the out-of-fold predictions.
    """
    folds = []
    out_of_fold = np.empty(len(y))
    splitter = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    for train_idx, valid_idx in splitter.split(X):
        fitted = fit_on_training_rows(
            model, X.iloc[train_idx], y.iloc[train_idx], drop_large
        )
        out_of_fold[valid_idx] = fitted.predict(X.iloc[valid_idx])
        folds.append(score(y.iloc[valid_idx], out_of_fold[valid_idx]))
    return pd.DataFrame(folds), out_of_fold


def bootstrap_ci(y_true, y_pred, n_resamples=2000) -> dict:
    """95% percentile interval of each metric, resampling test houses."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), len(y_true))
        samples.append(score(y_true[idx], y_pred[idx]))
    bounds = pd.DataFrame(samples).quantile([0.025, 0.975])
    return {name: bounds[name].tolist() for name in bounds}


def interval_half_width(y_true, out_of_fold, coverage=0.9) -> float:
    """Half-width, in log price, of a prediction interval (conformal style).

    Taken from out-of-fold errors, so the test set plays no part.
    """
    errors = np.sort(np.abs(np.log(y_true) - np.log(out_of_fold)))
    rank = int(np.ceil((len(errors) + 1) * coverage))
    return float(errors[min(rank, len(errors)) - 1])


def price_band_errors(y_true, y_pred, covered) -> pd.DataFrame:
    """Error and interval coverage by *actual* price."""
    frame = pd.DataFrame({"actual": np.asarray(y_true), "predicted": np.asarray(y_pred)})
    frame["band"] = pd.cut(
        frame["actual"],
        [0, 125_000, 175_000, 250_000, 350_000, np.inf],
        labels=["< $125k", "$125-175k", "$175-250k", "$250-350k", "> $350k"],
    )
    frame["covered"] = np.asarray(covered)
    error = frame["predicted"] - frame["actual"]
    frame["abs_error"] = error.abs()
    frame["pct_error"] = error / frame["actual"] * 100
    return frame.groupby("band", observed=False).agg(
        houses=("actual", "size"),
        mae=("abs_error", "mean"),
        median_bias_pct=("pct_error", "median"),
        interval_coverage=("covered", "mean"),
    )


def worst_predictions(X, y_true, y_pred, n=5) -> pd.DataFrame:
    columns = ["Neighborhood", "Gr Liv Area", "Overall Qual", "Overall Cond",
               "Year Built", "Sale Condition"]
    table = X[columns].copy()
    table["actual"] = np.asarray(y_true)
    table["predicted"] = np.round(y_pred).astype(int)
    table["error"] = table["predicted"] - table["actual"]
    return table.loc[table["error"].abs().sort_values(ascending=False).index[:n]]


# Columns that carry overlapping information and are shuffled together.
FEATURE_GROUPS = {
    "Size (floor areas, rooms)": [
        "Gr Liv Area", "1st Flr SF", "2nd Flr SF", "Total Bsmt SF",
        "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "TotRms AbvGrd",
    ],
    "Quality ratings": [
        "Overall Qual", "Exter Qual", "Kitchen Qual", "Bsmt Qual", "Heating QC",
    ],
    "Age": ["Year Built", "Year Remod/Add", "Garage Yr Blt"],
    "Garage": [
        "Garage Type", "Garage Finish", "Garage Cars", "Garage Area",
        "Garage Qual", "Garage Cond",
    ],
    "Location": ["Neighborhood", "MS Zoning", "Condition 1", "Condition 2"],
}


def group_importance(model, X, y, n_repeats=10) -> pd.Series:
    """Rise in MAE when a whole group of related columns is shuffled together."""
    rng = np.random.default_rng(SEED)
    base = mean_absolute_error(y, model.predict(X))
    result = {}
    for name, columns in FEATURE_GROUPS.items():
        rises = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            for col in columns:
                shuffled[col] = X[col].to_numpy()[order]
            rises.append(mean_absolute_error(y, model.predict(shuffled)) - base)
        result[name] = float(np.mean(rises))
    return pd.Series(result).sort_values(ascending=False)
