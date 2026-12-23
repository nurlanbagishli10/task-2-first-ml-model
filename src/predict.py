"""Predict sale prices with the saved model.

    python -m src.predict --example
    python -m src.predict --csv data/example_houses.csv
"""

import argparse
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data import ID_COLUMNS, ROOT, TARGET, read_csv
from src.evaluate import MAX_TRAIN_AREA
from src.features import FEATURES, NUMERIC, ORDINAL, clean

MODEL_PATH = ROOT / "models" / "model.joblib"
EXAMPLE_PATH = ROOT / "data" / "example_houses.csv"
KEY_COLUMNS = ["Gr Liv Area", "Overall Qual", "Neighborhood", "Year Built"]


def load_model(path=MODEL_PATH) -> dict:
    if not path.exists():
        raise SystemExit("No model file. Create it with: python -m src.train")
    bundle = joblib.load(path)
    if bundle["sklearn_version"] != sklearn.__version__:
        warnings.warn(
            f"Model was saved with scikit-learn {bundle['sklearn_version']}, this is "
            f"{sklearn.__version__}. Retrain with: python -m src.train"
        )
    return bundle


def check_input(houses: pd.DataFrame, known: dict) -> tuple[pd.DataFrame, list[str]]:
    """Return a safe copy of the input and a message for every problem found."""
    if houses.empty:
        raise ValueError("The input has no rows.")
    provided = [c for c in FEATURES if c in houses.columns]
    if not provided:
        raise ValueError(
            "None of the input columns is a known feature. Column names must match "
            "data/ames.csv, for example 'Gr Liv Area' and 'Overall Qual'."
        )

    houses = houses.copy()
    messages = []
    extra = sorted(set(houses.columns) - set(FEATURES) - {TARGET, *ID_COLUMNS})
    if extra:
        messages.append(f"Ignored unknown columns: {', '.join(extra)}")

    missing = [c for c in FEATURES if c not in houses.columns]
    if missing:
        messages.append(
            f"{len(missing)} of {len(FEATURES)} columns not provided; "
            "typical training values are used for them."
        )
    missing_key = [c for c in KEY_COLUMNS if c not in houses.columns]
    if missing_key:
        messages.append(
            f"Important columns missing: {', '.join(missing_key)}. "
            "The estimate is much less reliable without them."
        )

    for col in set(provided) & set(NUMERIC):
        number = pd.to_numeric(houses[col], errors="coerce")
        bad = houses[col].notna() & (number.isna() | (number < 0))
        if bad.any():
            values = sorted({str(v) for v in houses.loc[bad, col]})
            messages.append(f"{col}: invalid values {values} treated as missing.")

    cleaned = clean(houses)
    for col, allowed in known.items():
        if col not in houses.columns:
            continue
        unknown = cleaned[col].notna() & ~cleaned[col].isin(allowed)
        if unknown.any():
            values = sorted(set(cleaned.loc[unknown, col]))
            if col in ORDINAL:
                houses[col] = houses[col].mask(unknown.to_numpy())
                effect = f"treated as missing (expected one of {allowed})"
            else:
                effect = "not seen in training, so this column has no effect"
            messages.append(f"{col}: {values} {effect}.")

    if (cleaned["Gr Liv Area"] > MAX_TRAIN_AREA).any():
        messages.append(
            f"Living area above {MAX_TRAIN_AREA} sq ft is outside the training "
            "range; do not rely on that estimate."
        )
    year = cleaned["Yr Sold"]
    if ((year < 2006) | (year > 2010)).any():
        messages.append(
            "The model only knows 2006-2010 prices; it cannot price other years."
        )
    return houses, messages


def predict(houses: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, list[str]]:
    houses, messages = check_input(houses, bundle["known_categories"])
    price = bundle["model"].predict(houses)
    factor = np.exp(bundle["half_width"])
    result = pd.DataFrame(
        {"predicted_price": price, "low_90": price / factor, "high_90": price * factor},
        index=houses.index,
    ).round(-2).astype(int)
    return result, messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="price one example house")
    source.add_argument("--csv", help="price every row of a CSV file")
    args = parser.parse_args()

    try:
        houses = read_csv(EXAMPLE_PATH if args.example else args.csv)
        if args.example:
            houses = houses.head(1)
        result, messages = predict(houses, load_model())
    except (OSError, ValueError) as error:  # includes unreadable or empty CSV
        raise SystemExit(f"Error: {error}")

    for message in messages:
        print(f"Warning: {message}", file=sys.stderr)
    if args.example:
        print("Example house:")
        print(houses.iloc[0].to_string())
        row = result.iloc[0]
        print(f"\nEstimated sale price (2006-2010 market): ${row.predicted_price:,}")
        print(f"90% interval: ${row.low_90:,} to ${row.high_90:,}")
    else:
        print(result.to_csv(index_label="row"), end="")


if __name__ == "__main__":
    main()
