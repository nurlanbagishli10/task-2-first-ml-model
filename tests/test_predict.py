import numpy as np
import pandas as pd
import pytest

from src.data import read_csv
from src.predict import EXAMPLE_PATH, load_model, predict


@pytest.fixture(scope="module")
def bundle():
    return load_model()


@pytest.fixture
def house():
    return read_csv(EXAMPLE_PATH).head(1)


def test_example_houses(bundle):
    result, _ = predict(read_csv(EXAMPLE_PATH), bundle)
    assert (result["low_90"] < result["predicted_price"]).all()
    assert (result["predicted_price"] < result["high_90"]).all()
    assert result["predicted_price"].between(30_000, 800_000).all()


def test_missing_columns_are_reported_and_still_priced(bundle, house):
    result, messages = predict(house[["Lot Area"]], bundle)
    assert np.isfinite(result["predicted_price"]).all()
    assert any("Important columns missing" in m and "Gr Liv Area" in m for m in messages)


def test_unknown_categories_are_reported(bundle, house):
    house = house.assign(Neighborhood="Atlantis", **{"Kitchen Qual": "Superb"})
    result, messages = predict(house, bundle)
    assert np.isfinite(result["predicted_price"]).all()
    text = " ".join(messages)
    assert "Atlantis" in text and "Superb" in text


def test_invalid_numbers_are_reported(bundle, house):
    house = house.astype({"Lot Area": object}).assign(**{"Lot Area": "big"})
    result, messages = predict(house, bundle)
    assert np.isfinite(result["predicted_price"]).all()
    assert any("Lot Area" in m and "big" in m for m in messages)


def test_dwelling_code_read_as_float_still_matches(bundle, house):
    _, messages = predict(house.assign(**{"MS SubClass": 20.0}), bundle)
    assert not any("MS SubClass" in m for m in messages)


def test_very_large_house_is_flagged(bundle, house):
    _, messages = predict(house.assign(**{"Gr Liv Area": 5000}), bundle)
    assert any("outside the training range" in m for m in messages)


@pytest.mark.parametrize("frame", [pd.DataFrame({"colour": ["red"]}), pd.DataFrame()])
def test_unusable_input_is_refused(bundle, frame):
    with pytest.raises(ValueError):
        predict(frame, bundle)
