# Auto Insurance Pricing Model

A pricing model for car insurance: how often a driver is likely to claim, how much a claim is likely to cost, and so what premium covers the risk.

This is the core model a data scientist or pricing analyst works on at a property and casualty insurer. The project follows the method insurers actually use: a **frequency model** and a **severity model**, both generalized linear models (GLMs), multiplied together into a **pure premium**, with a **rate table** a pricing team could read and file.

## Contents

1. [The business problem](#the-business-problem)
2. [Results at a glance](#results-at-a-glance)
3. [Data](#data)
4. [Approach](#approach)
5. [Results in detail](#results-in-detail)
6. [Limitations](#limitations)
7. [How to run it](#how-to-run-it)
8. [Repository layout](#repository-layout)
9. [What I would do next](#what-i-would-do-next)

## The business problem

An insurer sells a promise: pay a premium now, and we pay your claims later. The price has to be set before anyone knows what the claims will be. So the central question in insurance is: **what will this policy cost us, on average?**

That expected claim cost is called the **pure premium**. The price the customer pays is the pure premium plus expenses, commission, a margin for very large claims, and profit.

Why not charge everyone the same average price? Because of **adverse selection**:

- Safe drivers are overcharged. A competitor with a better model offers them a lower price, and they leave.
- Risky drivers are undercharged. They stay, and more of them arrive.
- The insurer is left with the risky drivers at a price that does not cover them.

So the insurer needs a price that follows the risk. The industry standard is to split the problem in two:

```
pure premium  =  claim frequency  x  claim severity
(cost per year)  (claims per year)   (cost per claim)
```

They are modelled separately because different things drive them. Who has accidents is not the same question as how expensive an accident is.

A pricing model also has to meet requirements a typical machine learning model does not:

| Requirement | Why an insurer cares | Where it is handled here |
|---|---|---|
| Accounts for exposure | A policy in force for one month has less chance to claim than one in force all year | Claim rate as the target, exposure as the weight |
| Right in total | Premiums collected must cover claims paid | Predicted and actual totals compared |
| Right for each group | Otherwise some groups subsidise others | Decile tables of predicted against actual |
| Ranks risk well | To avoid adverse selection | Lorenz curve and Gini |
| Explainable as a rate table | Rates are reviewed by regulators and applied by agents | GLM relativities |

**The question for this project:** using what is known about a policy when it is sold, estimate its expected claim cost per year, and show how much better that is than one flat price.

## Results at a glance

All figures are from a held-out test set of 135,599 policies the models never saw.

**Frequency (claims per policy-year)**

| | Flat rate | Poisson GLM (final) | Gradient boosting (challenger) |
|---|---|---|---|
| Poisson deviance (lower is better) | 0.4705 | 0.4493 | **0.4427** |
| Gini (higher is better) | 0 | 0.285 | **0.315** |
| Predicted claims (actual: 5,234) | 5,300 | 5,305 | 5,317 |

- **The riskiest tenth of policies claims 5.4 times as often as the safest tenth**: 17.8 claims per 100 policy-years against 3.3. The riskiest tenth produces 24% of all claims.
- **The bonus-malus score is by far the strongest rating factor.** A driver with a score over 100 claims 7.3 times as often as a driver with the best score, all else equal.
- **The pure premium ranges widely**: 62 euros a year at the 5th percentile, 113 at the median, 328 at the 95th. A flat price would be 138.
- **Under a flat price, the safest tenth would pay 2.5 times their actual claim cost, and the riskiest tenth would pay 37% of theirs.** That gap is the adverse selection risk.
- **The model is right in total**: predicted claim cost on the test set is 9.86 million euros against 9.71 million actual, 1.5% over.
- **The severity model adds very little.** Claim size is close to unpredictable from these factors. Almost all of the pricing power comes from frequency.
- **Gradient boosting ranks risk somewhat better than the GLM** (Gini 0.315 against 0.285). The GLM is kept as the final model because it produces a rate table. The gap shows what the GLM is missing.

## Data

Real policy data from a French insurer: **677,991 motor third-party liability policies** and their **26,444 claims**, observed for about a year. It is the `freMTPL2` dataset from the `CASdatasets` R package, the standard public dataset for pricing work. The pipeline downloads it on first run. Full details and the column guide are in [`data/README.md`](data/README.md).

Three things about it shape the whole project:

1. **Claims are rare.** Only 3.7% of policies have a claim. The overall rate is 7.4 claims per 100 policy-years.
2. **Policies are in force for different lengths of time.** The total is 358,344 policy-years across 677,991 policies, so the average policy is observed for about half a year.
3. **Claim amounts are very skewed.** The average claim is 1,867 euros (after capping), but the largest in the raw data is over 4 million.

## Approach

### 1. One row per policy

Claims are capped at 100,000 euros each and added up per policy, then joined to the policy file. Exposure is capped at one year and claim counts at four, which removes a small number of recording errors.

### 2. Split 80/20

A random split by policy: 542,392 for training, 135,599 for testing. The data has no dates, so an out-of-time split is not possible (see Limitations).

### 3. Rating factors, banded

For the GLMs, each numeric factor is cut into bands, for example driver age into 18-20, 21-25, 26-30 and so on. This is how rate tables work: each band gets one multiplier. It also lets the model handle effects that are not straight lines, like driver age, where risk falls and then rises.

Each factor has a **base level**, the group everything else is compared with. The base policy here is a driver aged 41-50 with the best bonus-malus score, a car 1-4 years old with power 6, regular fuel, in a town of 100-499 people per km2, with the most common brand (B12) and region (Centre).

`Area` is left out. It is population density cut into six letters, so including both would count the same information twice. With both in the model, their effects are split between them arbitrarily and neither can be read.

### 4. Frequency: Poisson GLM

Claim counts are whole numbers, mostly zero, so the natural model is Poisson regression with a log link. Two things make it fit insurance:

- **Exposure.** The model predicts the claim *rate* (claims divided by exposure) and weights each policy by its exposure. A policy observed for a month counts for a twelfth of one observed all year.
- **The log link.** It makes effects multiplicative. The prediction is `base rate x factor 1 x factor 2 x ...`, which is exactly the shape of a rate table.

A gradient boosted model with the same Poisson loss is trained on the raw, unbanded factors as a **challenger**: it shows how much signal a flexible model can find that the GLM cannot.

### 5. Severity: Gamma GLM

Claim amounts are positive and right-skewed, so the standard choice is Gamma regression with a log link. It is fitted only on policies that had a claim, on the average cost per claim, weighted by the number of claims.

### 6. Pure premium

For every policy: predicted frequency x predicted severity = expected claim cost per year.

### 7. Checks

- **Poisson deviance** on the test set: the right error measure for counts.
- **Lorenz curve and Gini**: sort policies from safest to riskiest by prediction. Does the model put the claims where it said they would be?
- **Decile tables**: ten groups of equal exposure. Is predicted close to actual in each?
- **Totals**: does predicted claim cost match actual?

## Results in detail

### What the raw data shows

![Claim frequency by bonus-malus score](reports/figures/01_frequency_by_bonus_malus.png)

![Claim frequency by driver age](reports/figures/02_frequency_by_driver_age.png)

Drivers aged 18-20 claim about 24 times per 100 policy-years, three times the rate of drivers in their forties. But they are only 1% of the book.

### Frequency model

![Lorenz curve](reports/figures/03_frequency_lorenz.png)

The further a curve bends below the diagonal, the better the model separates risk. The safest 60% of policy-years, as ranked by the GLM, produce just under 40% of the claims.

A Gini of 0.29 looks low next to a credit model. That is normal for claim frequency: whether a given driver has an accident in a given year is mostly chance, and no model can predict chance. What matters is whether the *groups* are priced correctly:

![Predicted and actual frequency by decile](reports/figures/04_frequency_predicted_vs_actual.png)

| Decile of predicted risk | Actual claims per 100 policy-years | Predicted |
|---|---|---|
| 1 (safest) | 3.3 | 3.4 |
| 2 | 4.1 | 4.2 |
| 3 | 4.1 | 4.7 |
| 4 | 5.2 | 5.1 |
| 5 | 5.9 | 5.6 |
| 6 | 5.8 | 6.2 |
| 7 | 7.6 | 7.0 |
| 8 | 8.3 | 8.5 |
| 9 | 10.9 | 11.1 |
| 10 (riskiest) | 17.8 | 18.2 |

Predicted is within 0.6 claims per 100 policy-years of actual in every group.

### The rate table

The base policy has an expected 4.4 claims per 100 policy-years. Each factor multiplies that. The full table is in [`reports/frequency_relativities.csv`](reports/frequency_relativities.csv).

| Factor | Level | Multiplier against base |
|---|---|---|
| Bonus-malus | 51-60 | 1.62 |
| | 61-80 | 2.47 |
| | 81-100 | 3.20 |
| | over 100 | 7.34 |
| Population density | under 100 per km2 | 0.86 |
| | 10,000+ per km2 | 1.25 |
| Fuel | Diesel | 1.17 |
| Vehicle power | 9+ | 1.15 |
| Vehicle age | 11+ years | 0.85 |
| Driver age | 18-20 | 1.25 |
| | 26-30 | 0.59 |

![Bonus-malus relativities](reports/figures/05_relativity_bonus_malus.png)

![Driver age relativities](reports/figures/06_relativity_driver_age.png)

**The driver age result needs explaining.** In the raw data, drivers aged 21-30 claim *more* than drivers in their forties. In the model, their multiplier is *below* 1. Both are true, because the model's multipliers mean "all else equal".

Young drivers have not had time to earn a bonus, so most of them have a high bonus-malus score, and the model has already charged them for it through the bonus-malus multiplier. The age multiplier then says: compared with a 45-year-old *who has the same poor bonus-malus score*, a 28-year-old is the better risk. That makes sense. A 45-year-old with a poor score has had decades to earn a bonus and has not, which says something about their driving. A 28-year-old with the same score may simply be new.

This is the difference between a one-way view of the data and a multivariate model, and it is the main reason insurers use GLMs rather than pricing each factor from its own chart.

### Severity model

![Size of individual claims](reports/figures/07_claim_size_distribution.png)

More than 40% of all claims sit in a narrow spike between about 1,100 and 1,250 euros. That is not natural variation. They are fixed amounts (1,128, 1,172 and 1,204 euros are the most common values), which points to standard settlement amounts agreed between insurers rather than the assessed cost of each claim. A Gamma model cannot reproduce a spike like that.

| On the test set | Value |
|---|---|
| Actual average claim | 1,856 euros |
| Model's average prediction | 1,866 euros |
| Mean absolute error, one flat average | 1,566 euros |
| Mean absolute error, Gamma GLM | 1,561 euros |
| Range of predictions (5th to 95th percentile) | 1,493 to 2,344 euros |

The model is right on average, but barely better than predicting the same average claim for everyone. This is an honest result, and a common one: claim size depends mostly on the accident, not on the driver. The severity model does find a few effects, such as higher claim costs for drivers aged 18-20 (1.46 times base) and over 70 (1.30 times), but frequency does almost all the work in the premium.

### Pure premium

![Predicted and actual claim cost by decile](reports/figures/08_pure_premium_predicted_vs_actual.png)

Actual claim cost rises from 55 euros a year in the safest tenth to 370 in the riskiest, a factor of 6.8, and predictions follow it. The fit is rougher than for frequency (see groups 3 to 6) because claim cost is much noisier than claim counts: a few large claims can move a whole group.

![Claim cost against a flat premium](reports/figures/09_cost_vs_flat_premium.png)

This is the business case in one chart. If everyone paid the same average premium, the four safest groups would pay about twice what they cost, and the riskiest group would pay 37% of what it costs. Any competitor with a model like this one would take the safe half of the book.

## Limitations

- **Large claims are capped, so this is not the full cost.** Claims above 100,000 euros are cut to 100,000. Only 0.16% of claims are affected, but they hold about 18% of total claim cost in the raw data. A real price would add a separate large-loss loading on top of this pure premium.
- **Pure premium is not the price.** Expenses, commission, reinsurance, profit margin and what customers are willing to pay are all outside this project.
- **No dates.** The split is random. A real pricing model is tested on a later period than it was trained on, and adjusted for claims inflation.
- **Bonus-malus dominates, and it partly encodes past claims.** That is legitimate (it is a real rating factor in France), but it means the model says more about who has claimed before than about why.
- **Severity is weak**, for the reasons above. The fixed settlement amounts are a feature of this market and would need a different model, for example treating the fixed-amount claims separately.
- **The GLM assumes no interactions.** Each factor multiplies independently. The gradient boosting result (Gini 0.315 against 0.285) shows there is signal it misses.
- **Bands were chosen by judgement**, not optimised.
- **Fairness and regulation are not covered.** Which factors may be used in pricing depends on the jurisdiction. Using gender is not allowed in the EU, for example, and Canadian provinces have their own rules for auto insurance. This dataset has no gender column, but region and density can act as proxies for other characteristics and would need review.
- **One year of French data.** The numbers do not transfer to another market. The method does.

## How to run it

Requires Python 3.10 or later.

```bash
git clone https://github.com/SanfoCodes/auto-insurance-pricing-model.git
cd auto-insurance-pricing-model
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # downloads the data on first run, then takes under a minute
python -m pytest -q              # 9 tests
```

The pipeline rewrites everything under `reports/`.

## Repository layout

```
auto-insurance-pricing-model/
├── run_pipeline.py            Runs everything, start to finish
├── src/
│   ├── config.py              Paths, caps, split size, random seed
│   ├── data.py                Download, join claims to policies, split
│   ├── features.py            Bands and base levels; GLM and tree inputs
│   ├── models.py              Poisson GLM, gradient boosting, Gamma GLM, relativities
│   ├── metrics.py             Poisson deviance, Lorenz curve, Gini, decile table
│   └── plots.py               All figures
├── tests/test_project.py      Checks on the building blocks
├── data/README.md             Source, column guide, cleaning decisions
├── reports/
│   ├── metrics.json           Every number quoted in this README
│   ├── frequency_relativities.csv
│   ├── severity_relativities.csv
│   ├── frequency_deciles_glm.csv
│   ├── pure_premium_deciles.csv
│   ├── MODEL_CARD.md
│   └── figures/
└── docs/
    ├── INTERVIEW_GUIDE.md     Questions an interviewer might ask, with answers
    └── STUDY_PLAN.md          A path through the code, with exercises
```

## What I would do next

1. **Add interactions to the GLM**, starting with driver age x bonus-malus, guided by where gradient boosting beats it.
2. **Model the fixed-amount claims separately** from the rest in severity.
3. **Add a large-loss loading** so the premium covers claims above the cap.
4. **Fit a Tweedie GLM** that models claim cost in one step, and compare it with frequency x severity.
5. **Smooth the region effects** (credibility or regularisation), since some regions have few policies.
6. **Test on a later period**, with data that has dates.

## Tech stack

Python, pandas, NumPy, scikit-learn (PoissonRegressor, GammaRegressor, HistGradientBoostingRegressor), Matplotlib, pyreadr, pytest.
