"""Download the two source files, join them into one row per policy, and split."""
import urllib.request

import numpy as np
import pandas as pd
import pyreadr
from sklearn.model_selection import train_test_split

from . import config


def download():
    """Fetch the raw files once. They are not stored in the repository."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    for name in config.FILES.values():
        target = config.RAW / name
        if not target.exists():
            print("Downloading", name)
            urllib.request.urlretrieve(config.SOURCE + name, target)


def _read(key: str) -> pd.DataFrame:
    frame = pyreadr.read_r(str(config.RAW / config.FILES[key]))[key].reset_index(drop=True)
    frame["IDpol"] = frame["IDpol"].astype(str).astype(float).astype(int)
    return frame


def load() -> pd.DataFrame:
    """One row per policy: rating factors, exposure, number of claims and total claim amount."""
    download()
    policies = _read("freMTPL2freq")
    claims = _read("freMTPL2sev")

    # Cap each individual claim, then add up the claims on each policy.
    claims["ClaimAmount"] = claims["ClaimAmount"].clip(upper=config.MAX_CLAIM_AMOUNT)
    total = claims.groupby("IDpol")["ClaimAmount"].sum().rename("ClaimAmount")
    df = policies.merge(total, left_on="IDpol", right_index=True, how="left")
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0)

    df["ClaimNb"] = df["ClaimNb"].clip(upper=config.MAX_CLAIMS)
    df["Exposure"] = df["Exposure"].clip(upper=config.MAX_EXPOSURE)
    for col in ["VehBrand", "VehGas", "Area", "Region"]:
        df[col] = df[col].astype(str)
    return df


def split(df: pd.DataFrame):
    """Random 80/20 split by policy. The data has no dates, so an out-of-time split is not possible."""
    train, test = train_test_split(df, test_size=config.TEST_SIZE, random_state=config.SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def summary(df: pd.DataFrame) -> dict:
    return {
        "policies": int(len(df)),
        "policy_years": round(float(df["Exposure"].sum()), 1),
        "claims": int(df["ClaimNb"].sum()),
        "policies_with_a_claim": round(float((df["ClaimNb"] > 0).mean()), 4),
        "claims_per_policy_year": round(float(df["ClaimNb"].sum() / df["Exposure"].sum()), 4),
        "average_claim_amount": round(float(df["ClaimAmount"].sum() / df["ClaimNb"].sum()), 1),
        "claim_cost_per_policy_year": round(float(df["ClaimAmount"].sum() / df["Exposure"].sum()), 1),
    }
