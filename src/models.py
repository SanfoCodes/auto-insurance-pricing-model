"""The three models: how often a policy claims, how much a claim costs, and the two combined."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor, PoissonRegressor

from . import config


def fit_frequency_glm(X, claims, exposure):
    """Poisson GLM for claims per policy-year.

    The target is the claim rate (claims / exposure) and each policy is weighted by its
    exposure. That is the standard way to tell the model a policy in force for one month
    carries less information than one in force all year.
    """
    model = PoissonRegressor(alpha=1e-4, max_iter=500)
    return model.fit(X, claims / exposure, sample_weight=exposure)


def fit_frequency_gbm(X, claims, exposure):
    """Gradient boosted trees with a Poisson loss, to see what a flexible model adds."""
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=16,
        min_samples_leaf=200,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=config.SEED,
    )
    return model.fit(X, claims / exposure, sample_weight=exposure)


def fit_severity_glm(X, claim_amount, claims):
    """Gamma GLM for the average cost of a claim, fitted only on policies that had one."""
    has_claim = claims > 0
    model = GammaRegressor(alpha=1e-2, max_iter=1000)
    return model.fit(X[has_claim], claim_amount[has_claim] / claims[has_claim], sample_weight=claims[has_claim])


def relativities(model, columns) -> pd.DataFrame:
    """Turn GLM coefficients into multipliers against the base level of each factor.

    A relativity of 1.30 means 30% more claims (or cost) than the base level, all else equal.
    """
    table = pd.DataFrame({"term": columns, "relativity": np.exp(model.coef_)})
    table[["factor", "level"]] = table["term"].str.split(" = ", n=1, expand=True)
    return table[["factor", "level", "relativity"]]
