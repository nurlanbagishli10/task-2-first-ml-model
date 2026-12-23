import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from src.data import ID_COLUMNS, SEED, TARGET, read_csv
from src.evaluate import MAX_TRAIN_AREA, cross_validate, fit_on_training_rows
from src.features import FEATURES, NUMERIC, clean, make_model


def test_identifiers_and_target_are_not_features(data):
    X, _ = data
    assert not set(X.columns) & {TARGET, *ID_COLUMNS}
    assert sorted(X.columns) == sorted(FEATURES)


def test_split_is_disjoint_and_repeatable(data, split):
    X_train, X_test, y_train, y_test = split
    assert not set(X_train.index) & set(X_test.index)
    assert len(X_train) + len(X_test) == len(data[0])
    assert (X_train.index == y_train.index).all()
    assert (X_test.index == y_test.index).all()
    assert list(X_test.index[:3]) == list(data[0].sample(frac=1, random_state=SEED).index[:3])


def test_preprocessing_statistics_come_from_training_rows_only(split):
    X_train, _, y_train, _ = split
    model = fit_on_training_rows(make_model(Ridge()), X_train, y_train)
    columns = model.regressor_[0][-1]
    imputer = columns.named_transformers_["numeric"][0]
    used = X_train[~(X_train["Gr Liv Area"] > MAX_TRAIN_AREA)]
    frontage = NUMERIC.index("Lot Frontage")
    assert np.isclose(imputer.statistics_[frontage],
                      np.log1p(clean(used)["Lot Frontage"]).median())


class LargestSeen(DummyRegressor):
    """Records the largest house it was fitted on and how many it scored."""

    fitted, scored = [], []

    def fit(self, X, y):
        self.fitted.append(X["Gr Liv Area"].max())
        return super().fit(X, y)

    def predict(self, X):
        self.scored.append(len(X))
        return super().predict(X)


def test_area_rule_removes_training_rows_only(split):
    X_train, _, y_train, _ = split
    assert (X_train["Gr Liv Area"] > MAX_TRAIN_AREA).any()
    cross_validate(LargestSeen(), X_train, y_train)
    assert max(LargestSeen.fitted) <= MAX_TRAIN_AREA  # never fitted on them ...
    assert sum(LargestSeen.scored) == len(X_train)  # ... but every house is scored


def test_string_none_is_a_category_not_a_missing_value(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("Mas Vnr Type,Alley\nNone,NA\n")
    row = read_csv(path).iloc[0]
    assert row["Mas Vnr Type"] == "None"
    assert pd.isna(row["Alley"])


def test_absent_features_and_unknown_values_are_told_apart():
    houses = pd.DataFrame({
        # no garage / garage whose finish was not recorded
        "Garage Type": [np.nan, "Detchd"],
        "Garage Finish": [np.nan, np.nan],
        "Garage Area": [0, 360],
        "Lot Frontage": [np.nan, 60],
    })
    cleaned = clean(houses)
    assert cleaned.loc[0, "Garage Type"] == "None"
    assert cleaned.loc[0, "Garage Finish"] == "None"
    assert pd.isna(cleaned.loc[1, "Garage Finish"])
    assert pd.isna(cleaned.loc[0, "Lot Frontage"])
    # A column the input never had is unknown, not "house has none".
    assert cleaned["Alley"].isna().all()


def test_impossible_garage_year_falls_back_to_build_year():
    houses = pd.DataFrame({"Garage Yr Blt": [2207], "Year Built": [2006], "Yr Sold": [2007]})
    assert clean(houses).loc[0, "Garage Yr Blt"] == 2006
