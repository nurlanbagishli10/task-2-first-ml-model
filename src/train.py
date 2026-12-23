"""Compare candidates by cross-validation, then evaluate the chosen one once.

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge

from src import evaluate, plots
from src.data import ROOT, SEED, load_data, split_data
from src.features import NOMINAL, ORDINAL, clean, make_model

RIDGE_ALPHAS = [3, 10, 30, 100]
TREE_SETTINGS = [
    {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15},
    {"learning_rate": 0.05, "max_iter": 600, "max_leaf_nodes": 15},
    {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31},
]
# The two real models. The lower CV MAE wins if the gap is more than two
# standard errors of the fold-by-fold difference. Otherwise they are tied on the
# typical miss and the lower CV RMSE wins, because big misses hurt most.
CONTENDERS = ["ridge", "gradient_boosting"]
TIE_STANDARD_ERRORS = 2


def candidates() -> dict:
    """Every model family with the settings to try."""
    return {
        "median": [({}, DummyRegressor(strategy="median"))],
        "neighbourhood_median": [({}, evaluate.NeighbourhoodMedian())],
        "ridge": [({"alpha": a}, make_model(Ridge(alpha=a))) for a in RIDGE_ALPHAS],
        "gradient_boosting": [
            (p, make_model(HistGradientBoostingRegressor(
                **p, early_stopping=False, random_state=SEED)))
            for p in TREE_SETTINGS
        ],
    }


def compare(X_train, y_train, drop_large=True) -> dict:
    """Cross-validate every family and keep its best setting by CV MAE."""
    results = {}
    for name, settings in candidates().items():
        runs = []
        for params, model in settings:
            folds, out_of_fold = evaluate.cross_validate(
                model, X_train, y_train, drop_large
            )
            runs.append({"params": params, "model": model,
                         "folds": folds, "out_of_fold": out_of_fold})
        results[name] = min(runs, key=lambda r: r["folds"]["mae"].mean())
    return results


def select(results) -> tuple[str, dict]:
    first, second = (results[name]["folds"] for name in CONTENDERS)
    difference = first["mae"] - second["mae"]
    threshold = TIE_STANDARD_ERRORS * difference.std() / np.sqrt(len(difference))
    tied = abs(difference.mean()) <= threshold
    metric = "rmse" if tied else "mae"
    chosen = min(CONTENDERS, key=lambda name: results[name]["folds"][metric].mean())
    return chosen, {
        "mae_difference": float(difference.mean()),  # first minus second
        "threshold": float(threshold),
        "compared": CONTENDERS,
        "tied_on_mae": bool(tied),
        "decided_by": metric,
    }


def summarise(folds: pd.DataFrame) -> dict:
    return {m: {"mean": float(folds[m].mean()), "std": float(folds[m].std())}
            for m in folds}


def evaluate_on_test(results, X_train, X_test, y_train, y_test) -> dict:
    """Final step: refit the chosen model and score it on the held-out houses."""
    chosen, comparison = select(results)
    best = results[chosen]
    half_width = evaluate.interval_half_width(y_train, best["out_of_fold"])

    # The area rule was fixed in advance; these runs only report its effect.
    unfiltered_cv = {
        name: evaluate.cross_validate(results[name]["model"], X_train, y_train,
                                      drop_large=False)[0]
        for name in CONTENDERS
    }

    # Test set.
    model = evaluate.fit_on_training_rows(best["model"], X_train, y_train)
    predictions = model.predict(X_test)
    unfiltered = evaluate.fit_on_training_rows(
        best["model"], X_train, y_train, drop_large=False
    )
    covered = np.abs(np.log(y_test) - np.log(predictions)) <= half_width
    bands = evaluate.price_band_errors(y_test, predictions, covered)

    importance = permutation_importance(
        model, X_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=SEED, n_jobs=2,
    )
    importance = pd.DataFrame(
        {"mean": importance.importances_mean, "std": importance.importances_std},
        index=X_test.columns,
    ).sort_values("mean", ascending=False)

    large_train = X_train["Gr Liv Area"] > evaluate.MAX_TRAIN_AREA
    large_test = X_test["Gr Liv Area"] > evaluate.MAX_TRAIN_AREA
    metrics = {
        "data": {
            "rows": len(X_train) + len(X_test),
            "train_rows": len(X_train), "test_rows": len(X_test),
            "large_sales_dropped_from_training": int(large_train.sum()),
            "large_sales_in_test": int(large_test.sum()),
        },
        "cross_validation": {
            name: {"params": r["params"], **summarise(r["folds"])}
            for name, r in results.items()
        },
        "selection": {"chosen": chosen, **comparison},
        "test": {
            "point": evaluate.score(y_test, predictions),
            "ci95": evaluate.bootstrap_ci(y_test, predictions),
        },
        "large_sale_rule_effect": {
            "cross_validation_without_rule": {
                name: summarise(folds) for name, folds in unfiltered_cv.items()
            },
            "test_without_rule": evaluate.score(y_test, unfiltered.predict(X_test)),
        },
        "interval": {
            "nominal_coverage": 0.9,
            "factor": float(np.exp(half_width)),
            "test_coverage": float(covered.mean()),
        },
    }
    return {
        "metrics": metrics, "model": model, "half_width": half_width,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "predictions": predictions, "bands": bands, "importance": importance,
        "group_importance": evaluate.group_importance(model, X_test, y_test),
        "worst": evaluate.worst_predictions(X_test, y_test, predictions),
    }


def run() -> dict:
    """The whole workflow. Returns every object needed for reports."""
    X_train, X_test, y_train, y_test = split_data(*load_data())
    # Everything up to the choice of model sees the training part only.
    results = compare(X_train, y_train)
    return evaluate_on_test(results, X_train, X_test, y_train, y_test)


def known_categories(X_train) -> dict:
    """Values prediction accepts without a warning."""
    cleaned = clean(X_train)
    known = {col: sorted(cleaned[col].dropna().unique()) for col in NOMINAL}
    known.update({col: list(scale) for col, scale in ORDINAL.items()})
    return known


def save(output: dict, out_dir=ROOT) -> None:
    out_dir = Path(out_dir)
    reports, figures = out_dir / "reports", out_dir / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)

    bundle = {
        "model": output["model"],
        "half_width": output["half_width"],
        "known_categories": known_categories(output["X_train"]),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, out_dir / "models" / "model.joblib", compress=3)

    (reports / "metrics.json").write_text(
        json.dumps(output["metrics"], indent=2) + "\n")
    output["bands"].round(3).to_csv(reports / "error_by_price_band.csv")
    output["importance"].round(1).to_csv(reports / "permutation_importance.csv",
                                         index_label="feature")
    output["worst"].to_csv(reports / "worst_predictions.csv", index_label="row")

    plots.target_distribution(output["y_train"], figures / "target.png")
    plots.model_comparison(output["metrics"], figures / "model_comparison.png")
    plots.predicted_vs_actual(output["y_test"], output["predictions"],
                              figures / "predicted_vs_actual.png")
    plots.error_by_band(output["bands"], figures / "error_by_price_band.png")
    plots.importance(output["importance"], figures / "permutation_importance.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=ROOT, help="folder for models/ and reports/")
    args = parser.parse_args()

    output = run()
    save(output, args.out)
    m = output["metrics"]
    for name, r in m["cross_validation"].items():
        print(f"CV  {name:21s} MAE ${r['mae']['mean']:>7,.0f} +/- {r['mae']['std']:,.0f}"
              f"   R2 {r['r2']['mean']:.3f}  {r['params']}")
    print(f"chosen: {m['selection']['chosen']}")
    for name, value in m["test"]["point"].items():
        low, high = m["test"]["ci95"][name]
        print(f"test {name:10s} {value:12,.3f}   95% CI [{low:,.3f}, {high:,.3f}]")


if __name__ == "__main__":
    main()
