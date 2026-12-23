"""Row-wise cleaning rules and the preprocessing pipeline."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

QUALITY = ["None", "Po", "Fa", "TA", "Gd", "Ex"]
FINISH_TYPE = ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]

# Each list runs from worst to best.
ORDINAL = {
    **dict.fromkeys(
        ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC",
         "Kitchen Qual", "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC"],
        QUALITY,
    ),
    "Bsmt Exposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFin Type 1": FINISH_TYPE,
    "BsmtFin Type 2": FINISH_TYPE,
    "Garage Finish": ["None", "Unf", "RFn", "Fin"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "Paved Drive": ["N", "P", "Y"],
    "Lot Shape": ["IR3", "IR2", "IR1", "Reg"],
    "Land Slope": ["Sev", "Mod", "Gtl"],
}

# "MS SubClass" is a dwelling-type code written as a number, so it is nominal.
NOMINAL = [
    "MS SubClass", "MS Zoning", "Street", "Alley", "Land Contour", "Utilities",
    "Lot Config", "Neighborhood", "Condition 1", "Condition 2", "Bldg Type",
    "House Style", "Roof Style", "Roof Matl", "Exterior 1st", "Exterior 2nd",
    "Mas Vnr Type", "Foundation", "Heating", "Central Air", "Electrical",
    "Garage Type", "Fence", "Misc Feature", "Sale Type", "Sale Condition",
]

NUMERIC = [
    "Lot Frontage", "Lot Area", "Overall Qual", "Overall Cond", "Year Built",
    "Year Remod/Add", "Mas Vnr Area", "BsmtFin SF 1", "BsmtFin SF 2",
    "Bsmt Unf SF", "Total Bsmt SF", "1st Flr SF", "2nd Flr SF",
    "Low Qual Fin SF", "Gr Liv Area", "Bsmt Full Bath", "Bsmt Half Bath",
    "Full Bath", "Half Bath", "Bedroom AbvGr", "Kitchen AbvGr",
    "TotRms AbvGrd", "Fireplaces", "Garage Yr Blt", "Garage Cars",
    "Garage Area", "Wood Deck SF", "Open Porch SF", "Enclosed Porch",
    "3Ssn Porch", "Screen Porch", "Pool Area", "Misc Val", "Mo Sold", "Yr Sold",
]

FEATURES = NUMERIC + list(ORDINAL) + NOMINAL

# Sizes that act multiplicatively on price. On a log scale a linear model does
# not predict an exponentially growing price for a very large house.
LOG_COLUMNS = ["Lot Frontage", "Lot Area", "Total Bsmt SF", "1st Flr SF", "Gr Liv Area"]

# In these columns an empty value means "the house does not have this".
# key: column whose empty value signals absence
# evidence: columns that must be empty or 0 for that reading to be believed
# categories / amounts: what to fill when the feature is absent
ABSENCE_RULES = {
    "Alley": {"evidence": [], "categories": ["Alley"], "amounts": []},
    "Fence": {"evidence": [], "categories": ["Fence"], "amounts": []},
    "Misc Feature": {"evidence": [], "categories": ["Misc Feature"], "amounts": []},
    "Pool QC": {"evidence": ["Pool Area"], "categories": ["Pool QC"], "amounts": []},
    "Fireplace Qu": {
        "evidence": ["Fireplaces"], "categories": ["Fireplace Qu"], "amounts": [],
    },
    "Garage Type": {
        "evidence": ["Garage Area", "Garage Cars"],
        "categories": ["Garage Type", "Garage Finish", "Garage Qual", "Garage Cond"],
        "amounts": ["Garage Area", "Garage Cars"],
    },
    "Bsmt Qual": {
        "evidence": ["Total Bsmt SF"],
        "categories": ["Bsmt Qual", "Bsmt Cond", "Bsmt Exposure",
                       "BsmtFin Type 1", "BsmtFin Type 2"],
        "amounts": ["BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF",
                    "Bsmt Full Bath", "Bsmt Half Bath"],
    },
}


def clean(X: pd.DataFrame) -> pd.DataFrame:
    """Apply the data dictionary. Uses one row at a time, so it cannot leak.

    A column that is missing from the input altogether is *unknown*, not
    "feature absent": it is added as NaN and left to the imputers.
    """
    present = set(X.columns)
    X = X.reindex(columns=FEATURES)

    for col in NUMERIC:
        number = pd.to_numeric(X[col], errors="coerce").astype(float)
        X[col] = number.where(number >= 0)  # nothing here can be negative
    for col in [*ORDINAL, *NOMINAL]:
        values = X[col].astype(object)
        # A numeric code read as 20.0 must match the "20" seen in training.
        text = values.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        text = text.where(values.notna())
        X[col] = text.where(text.notna(), np.nan)

    for key, rule in ABSENCE_RULES.items():
        if key not in present:
            continue
        absent = X[key].isna()
        for col in rule["evidence"]:
            absent &= X[col].fillna(0) == 0
        for col in rule["categories"]:
            if col in present:
                X.loc[absent & X[col].isna(), col] = "None"
        for col in rule["amounts"]:
            if col in present:
                X.loc[absent & X[col].isna(), col] = 0.0

    # A garage cannot be built after the sale (one row says 2207). Such values,
    # and houses with no garage, fall back to the year the house was built.
    built_too_late = X["Garage Yr Blt"] > X["Yr Sold"].fillna(2010) + 1
    X.loc[built_too_late, "Garage Yr Blt"] = np.nan
    X["Garage Yr Blt"] = X["Garage Yr Blt"].fillna(X["Year Built"])
    return X


def log_sizes(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X[LOG_COLUMNS] = np.log1p(X[LOG_COLUMNS])
    return X


def build_preprocessor() -> Pipeline:
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
    )
    ordinal = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(categories=list(ORDINAL.values()),
                       handle_unknown="use_encoded_value", unknown_value=-1),
        StandardScaler(),
    )
    nominal = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    columns = ColumnTransformer(
        [("numeric", numeric, NUMERIC),
         ("ordinal", ordinal, list(ORDINAL)),
         ("nominal", nominal, NOMINAL)]
    )
    return make_pipeline(
        FunctionTransformer(clean), FunctionTransformer(log_sizes), columns
    )


def make_model(regressor) -> TransformedTargetRegressor:
    """Preprocessing plus regressor, fitted on log price, predicting dollars."""
    return TransformedTargetRegressor(
        regressor=make_pipeline(build_preprocessor(), regressor),
        func=np.log,
        inverse_func=np.exp,
    )
