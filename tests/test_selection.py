import pandas as pd

from src.train import select


def results(ridge_mae, boosting_mae, ridge_rmse, boosting_rmse):
    def folds(mae, rmse):
        return {"folds": pd.DataFrame({"mae": mae, "rmse": rmse})}

    return {"ridge": folds(ridge_mae, ridge_rmse),
            "gradient_boosting": folds(boosting_mae, boosting_rmse)}


def test_clear_mae_gap_decides_even_against_rmse():
    chosen, why = select(results([10, 11, 12], [20, 21, 22], [90] * 3, [30] * 3))
    assert chosen == "ridge" and why["decided_by"] == "mae"


def test_tie_on_mae_goes_to_the_lower_rmse():
    chosen, why = select(results([10, 20, 30], [12, 18, 31], [90] * 3, [30] * 3))
    assert chosen == "gradient_boosting" and why["decided_by"] == "rmse"
