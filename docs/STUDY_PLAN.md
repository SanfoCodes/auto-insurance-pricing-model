# Study plan

A path through the project, in the order the pipeline runs. Each step has something to read, something to run, and one change to make yourself. Making the changes is what turns this from a repo you have read into work you can defend.

## Before you start

```bash
pip install -r requirements.txt
python run_pipeline.py
python -m pytest -q
```

Confirm your numbers match `reports/metrics.json`.

## Step 1: The data (`src/data.py`, `data/README.md`)

- **Read:** the column guide, then `load()`.
- **Run:** in a Python shell, `from src import data; df = data.load()`, then `df.describe()`, `df["ClaimNb"].value_counts()` and `df["Exposure"].hist()`.
- **Change:** raise `MAX_CLAIM_AMOUNT` in `src/config.py` to 1,000,000 and rerun. What happens to the average claim and to the pure premium deciles? Put it back.
- **Be able to say:** what exposure is, what bonus-malus is, and why claims are capped.

## Step 2: One-way analysis (`rate_table` in `run_pipeline.py`)

- **Read:** `rate_table()`. Note it divides total claims by total exposure, not the average of each policy's rate.
- **Run:** `rate_table(df, "VehAge")` and `rate_table(df, "Density")`.
- **Change:** add a third chart for vehicle age to the pipeline.
- **Be able to say:** why `claims.sum() / exposure.sum()` is right and `(claims / exposure).mean()` is wrong.

## Step 3: Features (`src/features.py`)

- **Read:** `BANDS`, `banded_frame()` and `glm_matrix()`.
- **Run:** `features.banded_frame(df).head()` and `features.glm_matrix(df).columns`.
- **Change:** split the 31-40 driver age band into 31-35 and 36-40. Rerun. Do the two new relativities differ?
- **Change:** add `"Area"` back to `CATEGORICAL` and look at the density and area relativities. This shows why it was removed. (One test will fail; that is the point.) Put it back.
- **Be able to say:** what a base level is, and what `drop_first=True` does.

## Step 4: Frequency (`src/models.py`)

- **Read:** `fit_frequency_glm()` and `relativities()`.
- **Run:** `python run_pipeline.py`, then open `reports/frequency_relativities.csv`.
- **Do by hand:** price one policy. Take the base rate (0.0437) and multiply by the relativities for a 28-year-old with bonus-malus 90, diesel, in a city of 10,000+ per km2. Check it against `model.predict()`.
- **Change:** drop bonus-malus from `BANDS` and rerun. What happens to the Gini, and to the driver age relativities? This is the key exercise for understanding the driver age result.
- **Be able to say:** why the target is a rate, why exposure is the weight, and what the log link does.

## Step 5: The challenger (`fit_frequency_gbm`)

- **Read:** the settings, and `tree_matrix()`.
- **Change:** set `max_leaf_nodes=2` (trees with a single split cannot model interactions). How much of the gap to the GLM disappears?
- **Be able to say:** why the GLM is still the final model.

## Step 6: Metrics (`src/metrics.py`)

- **Read:** all four functions. They are short.
- **Run:** build a Lorenz curve for a random prediction and confirm the Gini is about zero.
- **Be able to say:** how to read the Lorenz chart, and why a Gini of 0.29 is acceptable here.

## Step 7: Severity (`fit_severity_glm`)

- **Read:** the function. Note the filter to policies with claims and the weight.
- **Run:** look at `reports/severity_relativities.csv` and figure 07.
- **Change:** remove claims between 1,100 and 1,250 euros before fitting. Does the model find more signal in the rest?
- **Be able to say:** why severity is hard to predict, and what the spike is.

## Step 8: Pure premium (`run_pipeline.py`, section 5)

- **Read:** how frequency and severity are multiplied, and the two decile charts.
- **Change:** replace predicted severity with the flat average. How much does the pure premium Gini change? This puts a number on "severity adds little".
- **Be able to say:** the adverse selection story from figure 09, in your own words.

## Step 9: Extend it

Pick one, and write up what you found in the README under your own heading:

1. Add an interaction between driver age and bonus-malus to the GLM.
2. Fit a Tweedie GLM (`sklearn.linear_model.TweedieRegressor`, power 1.9) for claim cost and compare deciles.
3. Add a large-loss loading: spread the capped-off claim cost evenly across all policy-years.

## Last step

Read `docs/INTERVIEW_GUIDE.md` and answer each question aloud without looking.
