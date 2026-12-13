"""Measures a pricing team uses. Each takes exposure into account."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance


def poisson_deviance(claims, exposure, predicted_rate) -> float:
    """How well predicted claim rates fit the observed counts. Lower is better."""
    return float(mean_poisson_deviance(claims / exposure, predicted_rate, sample_weight=exposure))


def lorenz_curve(actual, exposure, predicted_rate):
    """Sort policies from safest to riskiest by prediction, then accumulate exposure and actual claims."""
    order = np.argsort(predicted_rate)
    cum_exposure = np.cumsum(np.asarray(exposure)[order]) / np.sum(exposure)
    cum_actual = np.cumsum(np.asarray(actual)[order]) / np.sum(actual)
    return np.insert(cum_exposure, 0, 0.0), np.insert(cum_actual, 0, 0.0)


def gini(actual, exposure, predicted_rate) -> float:
    """0 = the model cannot tell risky from safe policies. Higher = better separation."""
    x, y = lorenz_curve(actual, exposure, predicted_rate)
    return float(1 - 2 * np.trapezoid(y, x))


def decile_table(actual, exposure, predicted_rate, bins: int = 10) -> pd.DataFrame:
    """Ten groups of equal exposure, safest to riskiest, comparing what was predicted with what happened."""
    df = pd.DataFrame({"actual": np.asarray(actual), "exposure": np.asarray(exposure), "rate": np.asarray(predicted_rate)})
    df = df.sort_values("rate")
    share = df["exposure"].cumsum() / df["exposure"].sum()
    df["decile"] = np.minimum((share * bins).astype(int) + 1, bins)
    df["expected"] = df["rate"] * df["exposure"]
    table = df.groupby("decile").agg(exposure=("exposure", "sum"), actual=("actual", "sum"), expected=("expected", "sum"))
    table["actual_per_year"] = table["actual"] / table["exposure"]
    table["predicted_per_year"] = table["expected"] / table["exposure"]
    return table.reset_index()
