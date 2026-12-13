"""Rating factors, prepared two ways: banded and one-hot encoded for the GLMs, numeric for the boosted trees.

Build these on the full dataset before splitting, so train and test share the same columns.
"""
import numpy as np
import pandas as pd

# Bands of the kind a pricing team would put in a rate table: (bin edges, labels, base level).
# The base level is the one every other level is compared with.
BANDS = {
    "DrivAge": ([17, 20, 25, 30, 40, 50, 60, 70, 120], ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"], "41-50"),
    "VehAge": ([-1, 0, 4, 10, 200], ["0 (new)", "1-4", "5-10", "11+"], "1-4"),
    "BonusMalus": ([0, 50, 60, 80, 100, 400], ["50 (best)", "51-60", "61-80", "81-100", "over 100"], "50 (best)"),
    "Density": ([0, 100, 500, 2000, 10000, 1e9], ["under 100", "100-499", "500-1,999", "2,000-9,999", "10,000+"], "100-499"),
    "VehPower": ([0, 4, 5, 6, 7, 8, 100], ["4", "5", "6", "7", "8", "9+"], "6"),
}
# "Area" is left out on purpose: it is just population density cut into six letters (A-F),
# so using both would count the same information twice.
CATEGORICAL = ["VehGas", "VehBrand", "Region"]

FACTOR_NAMES = {
    "DrivAge": "Driver age",
    "VehAge": "Vehicle age (years)",
    "BonusMalus": "Bonus-malus score",
    "Density": "Population density (people per km2)",
    "VehPower": "Vehicle power",
    "VehGas": "Fuel",
    "VehBrand": "Vehicle brand",
    "Region": "Region",
}


def band(series: pd.Series, factor: str) -> pd.Categorical:
    """Cut a numeric factor into its bands, in natural order."""
    edges, labels, _ = BANDS[factor]
    return pd.Categorical(pd.cut(series, bins=edges, labels=labels).astype(str), categories=labels)


def banded_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Every rating factor as a category, with the base level listed first."""
    out = pd.DataFrame(index=df.index)
    for factor, (_, labels, base) in BANDS.items():
        ordered = [base] + [label for label in labels if label != base]
        out[factor] = pd.Categorical(band(df[factor], factor).astype(str), categories=ordered)
    for factor in CATEGORICAL:
        # Base level = the most common category, so relativities read as "compared with the typical policy".
        levels = df[factor].value_counts().index.tolist()
        out[factor] = pd.Categorical(df[factor], categories=levels)
    return out


def base_levels(df: pd.DataFrame) -> dict:
    return {factor: values.cat.categories[0] for factor, values in banded_frame(df).items()}


def glm_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot columns with the base level of each factor dropped."""
    return pd.get_dummies(banded_frame(df), drop_first=True, prefix_sep=" = ").astype(float)


def tree_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Raw numbers for the boosted trees, which find their own cut points."""
    out = df[["DrivAge", "VehAge", "BonusMalus", "VehPower"]].astype(float).copy()
    out["LogDensity"] = np.log(df["Density"].astype(float))
    for factor in CATEGORICAL:
        levels = df[factor].value_counts().index.tolist()
        out[factor] = pd.Categorical(df[factor], categories=levels).codes.astype(float)
    return out
