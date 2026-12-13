"""Small checks on the building blocks. They use made-up data, so they run without the download."""
import numpy as np
import pandas as pd
import pytest

from src import config, features, metrics, models


@pytest.fixture
def policies():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({
        "DrivAge": rng.integers(18, 90, n),
        "VehAge": rng.integers(0, 25, n),
        "BonusMalus": rng.choice([50, 55, 70, 90, 120], n, p=[0.6, 0.15, 0.15, 0.07, 0.03]),
        "Density": rng.integers(1, 27000, n),
        "VehPower": rng.integers(4, 15, n),
        "VehGas": rng.choice(["Regular", "Diesel"], n),
        "VehBrand": rng.choice(["B1", "B2", "B12"], n),
        "Region": rng.choice(["Centre", "Bretagne"], n),
        "Exposure": rng.uniform(0.1, 1.0, n),
    })
    true_rate = 0.05 * np.where(df["BonusMalus"] > 60, 3.0, 1.0)
    df["ClaimNb"] = rng.poisson(true_rate * df["Exposure"])
    df["ClaimAmount"] = df["ClaimNb"] * rng.gamma(2.0, 900.0, n)
    return df


def test_every_value_lands_in_a_band(policies):
    banded = features.banded_frame(policies)
    assert not banded.isna().any().any()


def test_base_level_is_listed_first(policies):
    banded = features.banded_frame(policies)
    for factor, (_, _, base) in features.BANDS.items():
        assert banded[factor].cat.categories[0] == base


def test_glm_matrix_drops_one_level_per_factor(policies):
    banded = features.banded_frame(policies)
    expected = sum(len(banded[c].cat.categories) - 1 for c in banded)
    assert features.glm_matrix(policies).shape[1] == expected


def test_area_is_not_a_rating_factor():
    assert "Area" not in features.CATEGORICAL


def test_gini_is_zero_for_a_flat_prediction_and_positive_for_a_good_one(policies):
    claims, exposure = policies["ClaimNb"].to_numpy(), policies["Exposure"].to_numpy()
    rng = np.random.default_rng(1)
    assert abs(metrics.gini(claims, exposure, rng.uniform(size=len(policies)))) < 0.1
    good = np.where(policies["BonusMalus"] > 60, 0.15, 0.05)
    assert metrics.gini(claims, exposure, good) > 0.15


def test_decile_table_keeps_all_claims_and_exposure(policies):
    claims, exposure = policies["ClaimNb"].to_numpy(), policies["Exposure"].to_numpy()
    table = metrics.decile_table(claims, exposure, np.linspace(0.01, 0.2, len(policies)))
    assert len(table) == 10
    assert table["actual"].sum() == claims.sum()
    assert table["exposure"].sum() == pytest.approx(exposure.sum())
    assert table["exposure"].max() / table["exposure"].min() < 1.05


def test_frequency_glm_recovers_the_total_and_the_main_effect(policies):
    X = features.glm_matrix(policies)
    claims, exposure = policies["ClaimNb"].to_numpy(), policies["Exposure"].to_numpy()
    model = models.fit_frequency_glm(X, claims, exposure)
    predicted = (model.predict(X) * exposure).sum()
    assert predicted == pytest.approx(claims.sum(), rel=0.02)
    rel = models.relativities(model, X.columns).set_index(["factor", "level"])["relativity"]
    assert rel[("BonusMalus", "61-80")] > 1.5


def test_severity_glm_predicts_positive_amounts(policies):
    X = features.glm_matrix(policies)
    model = models.fit_severity_glm(X, policies["ClaimAmount"].to_numpy(), policies["ClaimNb"].to_numpy())
    assert (model.predict(X) > 0).all()


def test_caps_are_sensible():
    assert config.MAX_EXPOSURE == 1.0
    assert config.MAX_CLAIM_AMOUNT >= 50_000
