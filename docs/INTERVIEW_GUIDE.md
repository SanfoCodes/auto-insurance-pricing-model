# Interview guide

How to talk about this project, and the questions it is likely to raise. All numbers are from `reports/metrics.json`.

## The 60-second version

"I built a pricing model for car insurance on real data from a French insurer, about 678,000 policies. I followed the method insurers use: a Poisson GLM for how often a policy claims, a Gamma GLM for how much a claim costs, and multiplied them to get the pure premium, which is the expected claim cost per year. The model separates risk well: the riskiest tenth of policies claims 5.4 times as often as the safest tenth, and predicted cost matches actual within 1.5% in total. I also trained gradient boosting as a challenger. It ranks a bit better, but I kept the GLM because it gives a rate table people can read. The most useful finding was that the severity model adds almost nothing, so nearly all the pricing power comes from frequency."

## Core concepts

**What is exposure and why does it matter?**
Exposure is how long a policy was in force, in years. A policy in force for a month has a twelfth of the chance to claim. If you ignore it, short policies look safe when they are just short. I model the claim rate, claims divided by exposure, and weight each policy by its exposure. That is mathematically the same as a Poisson model on counts with log exposure as an offset.

**Why Poisson for frequency?**
Claim counts are non-negative whole numbers and mostly zero. Poisson is the standard distribution for counts of rare events. With a log link, the effects multiply, which is the structure of a rate table.

**Why Gamma for severity?**
Claim amounts are positive and right-skewed, and their spread grows with their size. Gamma has those properties. A normal distribution would allow negative amounts and assume constant spread.

**Why model frequency and severity separately?**
Different things drive them, and there is far more data for frequency: every policy tells you something about frequency, but only the 3.7% with a claim tell you about severity. Separating them also shows where the signal is. Here it is almost all in frequency.

**What is a relativity?**
The multiplier for one level of a factor against the base level, all else equal. It is the exponential of the GLM coefficient. Bonus-malus over 100 has a relativity of 7.34: that driver is expected to claim 7.34 times as often as an otherwise identical driver with the best score.

**What is pure premium?**
Expected claim cost per policy per year. It is not the price. The price adds expenses, a loading for large claims, and profit.

**What is adverse selection?**
If you charge everyone the average, good risks are overcharged and leave for a competitor, bad risks stay. In my test set, under a flat price the safest tenth would pay 2.5 times their cost and the riskiest tenth 37% of theirs.

## Questions about my choices

**Why a GLM when gradient boosting scored better?**
Gini 0.285 against 0.315, so boosting does find more. But pricing needs a rate table: something a regulator can review, an underwriter can explain, and a system can apply. A GLM is that table. The usual practice, which I followed, is to keep the GLM and use the boosted model as a challenger to find what the GLM is missing, mainly interactions, then add those to the GLM.

**Why did you band the variables?**
Two reasons. Rate tables are built from bands. And banding lets a GLM capture curved effects: driver age is not a straight line. The cost is that bands are chosen by judgement and risk jumps at the edges. Splines are the alternative.

**Why did you drop Area?**
It is population density cut into six letters. With both in the model, I saw the Area E coefficient exactly equal the density 2,000-9,999 coefficient: the model was splitting one effect across two columns. Neither could be read. I kept density because it is the underlying number.

**Why cap claims at 100,000?**
One 4 million euro claim would dominate the severity model, and it is mostly chance which policy has it. Capping is standard. The honest cost is that the capped part, about 18% of total claim cost, is not in my premium. An insurer would add it back as a large-loss loading spread across policies.

**Your Gini is only 0.29. Is that good?**
For claim frequency, yes, it is typical. Accidents in a single year are mostly chance. The right test is not whether I can predict each driver, but whether groups are priced correctly, and predicted is within 0.6 claims per 100 policy-years of actual in every decile.

**Why is your severity model so weak?**
Mean absolute error is 1,561 euros against 1,566 for a flat average. Two reasons. Claim size depends on the accident more than on the driver. And over 40% of the claims are fixed amounts around 1,100 to 1,250 euros, which look like standard settlements between insurers, so there is nothing to predict there. I report it as it is. A next step would be to model fixed-amount claims separately.

**Young drivers have a relativity below 1. Is that a bug?**
No, and it is the most interesting result. In the raw data drivers aged 21-30 claim more. But they also have high bonus-malus scores because they have not had time to earn a bonus, and the model already charges for that. The age relativity is "all else equal": against a 45-year-old with the same poor score, the younger driver is the better risk, because the 45-year-old has had decades to earn a bonus and has not. It shows why you need a multivariate model rather than one-way charts.

**How do you know it is not overfitting?**
A held-out test set of 135,599 policies. The GLM has about 55 parameters fitted on 542,000 policies, so there is little room to overfit. Predicted and actual totals agree within 1.5% on the test set.

## Harder questions

**What about interactions?**
The GLM has none. The boosting gap suggests some exist. I would look first at driver age with bonus-malus, and vehicle power with driver age.

**What is a Tweedie model?**
A single GLM for claim cost that handles the mass at zero and the skewed positive amounts together. It is the one-step alternative to frequency x severity. I would fit it as a comparison.

**How would this go into production?**
The relativities become a rate table in the policy system. Before that: test on a later period, adjust for inflation, add loadings, check the impact on existing customers (how many prices rise or fall and by how much), and get regulatory approval where it is required.

**How would you monitor it?**
Actual against expected claims by rating factor each quarter, the mix of new business by band (are we attracting the groups we underprice?), and loss ratio by decile.

**Is it fair to use these factors?**
That depends on the jurisdiction. The EU bans gender in pricing. Canadian provinces regulate auto rating factors, and some restrict territory or credit-based factors. This data has no gender, but region and density can act as proxies. I did not do a fairness review here and say so in the limitations.

**What would you change with more time?**
Interactions, a separate treatment of fixed-amount claims, a large-loss loading, a Tweedie comparison, and smoothing for small regions.

## Numbers to remember

| | |
|---|---|
| Policies / claims | 677,991 / 26,444 |
| Overall frequency | 7.4 claims per 100 policy-years |
| Policies with a claim | 3.7% |
| Frequency Gini, GLM / boosting | 0.285 / 0.315 |
| Riskiest decile vs safest (frequency) | 17.8 vs 3.3 per 100 policy-years (5.4x) |
| Bonus-malus over 100 relativity | 7.34 |
| Pure premium 5th / median / 95th percentile | 62 / 113 / 328 euros |
| Predicted vs actual total cost | +1.5% |
| Severity MAE, GLM vs flat | 1,561 vs 1,566 euros |
