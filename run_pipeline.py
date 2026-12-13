"""Run the whole project: data -> frequency model -> severity model -> pure premium -> reports.

    python run_pipeline.py
"""
import json

import numpy as np
import pandas as pd

from src import config, data, features, metrics, models, plots


def rate_table(df, factor):
    """Observed claims per policy-year for each band of one factor."""
    bands = features.band(df[factor], factor)
    grouped = df.groupby(bands, observed=False).agg(claims=("ClaimNb", "sum"), exposure=("Exposure", "sum"))
    grouped["rate"] = grouped["claims"] / grouped["exposure"]
    grouped["share"] = grouped["exposure"] / grouped["exposure"].sum()
    return grouped


def main():
    config.REPORTS.mkdir(exist_ok=True)

    # 1. Data: one row per policy, features built before the split so columns match
    df = data.load()
    X_glm_all, X_tree_all = features.glm_matrix(df), features.tree_matrix(df)
    train, test = data.split(df.assign(row=np.arange(len(df))))
    Xg_train, Xg_test = X_glm_all.iloc[train["row"]], X_glm_all.iloc[test["row"]]
    Xt_train, Xt_test = X_tree_all.iloc[train["row"]], X_tree_all.iloc[test["row"]]
    results = {"data": data.summary(df), "rows": {"train": len(train), "test": len(test)}}
    print(json.dumps(results["data"], indent=2))

    plots.rate_by_band(rate_table(train, "BonusMalus"), "Claim frequency by bonus-malus score", "Bonus-malus score (50 is the best)", "01_frequency_by_bonus_malus.png")
    plots.rate_by_band(rate_table(train, "DrivAge"), "Claim frequency by driver age", "Driver age", "02_frequency_by_driver_age.png")

    # 2. Frequency: how many claims per policy-year
    y_train, e_train = train["ClaimNb"].to_numpy(), train["Exposure"].to_numpy()
    y_test, e_test = test["ClaimNb"].to_numpy(), test["Exposure"].to_numpy()
    flat_rate = y_train.sum() / e_train.sum()
    freq_glm = models.fit_frequency_glm(Xg_train, y_train, e_train)
    freq_gbm = models.fit_frequency_gbm(Xt_train, y_train, e_train)
    rate_flat = np.full(len(test), flat_rate)
    rate_glm, rate_gbm = freq_glm.predict(Xg_test), freq_gbm.predict(Xt_test)

    results["frequency_test"] = {}
    for name, rate in [("flat_rate", rate_flat), ("poisson_glm", rate_glm), ("gradient_boosting", rate_gbm)]:
        results["frequency_test"][name] = {
            "poisson_deviance": round(metrics.poisson_deviance(y_test, e_test, rate), 4),
            "gini": round(metrics.gini(y_test, e_test, rate), 4) if name != "flat_rate" else 0.0,
            "predicted_claims": round(float((rate * e_test).sum()), 1),
            "actual_claims": int(y_test.sum()),
        }
    plots.lorenz(
        [("Gradient boosting", *metrics.lorenz_curve(y_test, e_test, rate_gbm)), ("Poisson GLM", *metrics.lorenz_curve(y_test, e_test, rate_glm))],
        "03_frequency_lorenz.png", "How well each model separates risky from safe policies", "Share of actual claims",
    )
    freq_deciles = metrics.decile_table(y_test, e_test, rate_glm)
    freq_deciles.to_csv(config.REPORTS / "frequency_deciles_glm.csv", index=False)
    plots.predicted_vs_actual(freq_deciles, "04_frequency_predicted_vs_actual.png", "Poisson GLM: predicted and actual claim frequency (test set)", "Claims per 100 policy-years", scale=100)

    # 3. The rate table: what each factor does to claim frequency, all else equal
    rel = models.relativities(freq_glm, Xg_train.columns)
    rel.to_csv(config.REPORTS / "frequency_relativities.csv", index=False)
    bases = features.base_levels(df)
    results["frequency_base_rate"] = round(float(np.exp(freq_glm.intercept_)), 4)
    plots.relativity_bars(rel, "BonusMalus", features.BANDS["BonusMalus"][1], bases["BonusMalus"], "Effect of the bonus-malus score on claim frequency (GLM)", "05_relativity_bonus_malus.png")
    plots.relativity_bars(rel, "DrivAge", features.BANDS["DrivAge"][1], bases["DrivAge"], "Effect of driver age on claim frequency (GLM)", "06_relativity_driver_age.png")

    # 4. Severity: the average cost of a claim
    a_train, a_test = train["ClaimAmount"].to_numpy(), test["ClaimAmount"].to_numpy()
    sev_glm = models.fit_severity_glm(Xg_train, a_train, y_train)
    flat_severity = a_train.sum() / y_train.sum()
    sev_pred = sev_glm.predict(Xg_test)
    has_claim = y_test > 0
    actual_avg = a_test[has_claim] / y_test[has_claim]
    weights = y_test[has_claim]
    results["severity_test"] = {
        "claims_in_test": int(weights.sum()),
        "actual_average_claim": round(float(a_test.sum() / y_test.sum()), 1),
        "flat_average_claim": round(float(flat_severity), 1),
        "glm_mean_predicted_claim": round(float(np.average(sev_pred[has_claim], weights=weights)), 1),
        "mean_abs_error_flat": round(float(np.average(np.abs(actual_avg - flat_severity), weights=weights)), 1),
        "mean_abs_error_glm": round(float(np.average(np.abs(actual_avg - sev_pred[has_claim]), weights=weights)), 1),
        "glm_prediction_range": [round(float(np.percentile(sev_pred, 5)), 0), round(float(np.percentile(sev_pred, 95)), 0)],
    }
    models.relativities(sev_glm, Xg_train.columns).to_csv(config.REPORTS / "severity_relativities.csv", index=False)
    claims_raw = data._read("freMTPL2sev")["ClaimAmount"].clip(upper=config.MAX_CLAIM_AMOUNT)
    plots.severity_histogram(claims_raw, "07_claim_size_distribution.png")
    results["severity_test"]["share_of_claims_capped"] = round(float((claims_raw >= config.MAX_CLAIM_AMOUNT).mean()), 5)

    # 5. Pure premium: expected claim cost per policy-year = frequency x severity
    premium = rate_glm * sev_pred
    flat_premium = flat_rate * flat_severity
    results["pure_premium_test"] = {
        "flat_premium_per_policy_year": round(float(flat_premium), 1),
        "predicted_total_cost": round(float((premium * e_test).sum()), 0),
        "actual_total_cost": round(float(a_test.sum()), 0),
        "gini": round(metrics.gini(a_test, e_test, premium), 4),
        "premium_5th_percentile": round(float(np.percentile(premium, 5)), 1),
        "premium_median": round(float(np.median(premium)), 1),
        "premium_95th_percentile": round(float(np.percentile(premium, 95)), 1),
    }
    premium_deciles = metrics.decile_table(a_test, e_test, premium)
    premium_deciles.to_csv(config.REPORTS / "pure_premium_deciles.csv", index=False)
    plots.predicted_vs_actual(premium_deciles, "08_pure_premium_predicted_vs_actual.png", "Predicted and actual claim cost per policy-year (test set)", "Claim cost per policy-year (euros)")
    actual_average_cost = a_test.sum() / e_test.sum()
    plots.flat_premium(premium_deciles, actual_average_cost, "09_cost_vs_flat_premium.png")
    results["pure_premium_test"]["safest_decile_cost_vs_flat"] = round(float(premium_deciles.loc[0, "actual_per_year"] / actual_average_cost), 3)
    results["pure_premium_test"]["riskiest_decile_cost_vs_flat"] = round(float(premium_deciles.loc[9, "actual_per_year"] / actual_average_cost), 3)

    with open(config.REPORTS / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps({k: results[k] for k in ["frequency_test", "severity_test", "pure_premium_test"]}, indent=2))


if __name__ == "__main__":
    main()
