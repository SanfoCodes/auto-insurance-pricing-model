# Model card: auto insurance pure premium

| | |
|---|---|
| **Purpose** | Estimate the expected claim cost per year of a motor third-party liability policy, for pricing |
| **Models** | Frequency: Poisson GLM (log link). Severity: Gamma GLM (log link). Pure premium = frequency x severity |
| **Challenger** | Gradient boosted trees with Poisson loss, for frequency only |
| **Data** | freMTPL2 (French insurer, about one year): 677,991 policies, 26,444 claims |
| **Split** | Random 80/20 by policy, seed 42 |
| **Inputs** | Driver age, vehicle age, vehicle power, bonus-malus, population density, fuel, vehicle brand, region |
| **Not used** | Area (duplicate of density) |
| **Output** | Claims per policy-year, euros per claim, euros per policy-year |

## Performance on the test set (135,599 policies, 71,743 policy-years)

| Measure | Flat | GLM | Gradient boosting |
|---|---|---|---|
| Frequency Poisson deviance | 0.4705 | 0.4493 | 0.4427 |
| Frequency Gini | 0 | 0.285 | 0.315 |
| Predicted claims / actual | 5,300 / 5,234 | 5,305 / 5,234 | 5,317 / 5,234 |

| Pure premium (GLM x GLM) | |
|---|---|
| Gini on claim cost | 0.340 |
| Predicted total / actual total | 9.86m / 9.71m euros (+1.5%) |
| Actual cost, safest decile to riskiest | 55 to 370 euros per policy-year |

## Known weaknesses

- Claims are capped at 100,000 euros; the capped amounts hold about 18% of raw claim cost. No large-loss loading.
- Severity model is barely better than a flat average (mean absolute error 1,561 against 1,566 euros).
- No interactions in the GLM.
- No out-of-time validation; no inflation adjustment.
- Not reviewed against any jurisdiction's rating rules.

## Not for

Setting real prices. This is a pure premium on capped claims from one French portfolio.
