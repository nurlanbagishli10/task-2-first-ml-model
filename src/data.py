"""Loading the Ames data and splitting it."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ames.csv"
TARGET = "SalePrice"
# Row identifiers, not properties of a house: the row number this copy added,
# the observation number, and the county parcel ID (which encodes location and
# would let a model memorise parcels).
ID_COLUMNS = ["Unnamed: 0", "Order", "PID"]
SEED = 2026
TEST_SIZE = 0.2

# pandas' default missing-value list includes "None", which is a real category
# of "Mas Vnr Type" (no masonry veneer). So the list is spelled out here.
NA_STRINGS = ["", "NA", "N/A", "NaN", "nan"]


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=NA_STRINGS)


def load_data(path=DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = read_csv(path)
    X = df.drop(columns=[TARGET, *ID_COLUMNS], errors="ignore")
    return X, df[TARGET]


def split_data(X, y):
    """Plain random 80/20 split, made before any statistic is computed."""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)
