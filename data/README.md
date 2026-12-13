# Data

## Source

**freMTPL2**: French motor third-party liability insurance. One file of policies (`freMTPL2freq`) and one file of individual claims (`freMTPL2sev`), from the `CASdatasets` R package.

- Package: Dutang, C. and Charpentier, A. *CASdatasets: Insurance datasets.* https://github.com/dutangc/CASdatasets
- Files used: `data/freMTPL2freq.rda` and `data/freMTPL2sev.rda` from that repository.

The files are **not stored in this repository**. `python run_pipeline.py` downloads them into `data/raw/` the first time it runs (about 9 MB), and reads them with `pyreadr`.

It is the standard teaching and benchmarking dataset for insurance pricing, and it is real policy data from a French insurer, observed for about one year.

## What third-party liability means

The cover pays for damage the policyholder causes to **other people**. It does not pay for the policyholder's own car. So a claim here means "this driver was at fault for damage to someone else".

## Policies file: one row per policy (677,991 rows)

| Column | Meaning |
|---|---|
| `IDpol` | Policy ID. Links the two files. |
| `ClaimNb` | Number of claims during the period the policy was in force. |
| `Exposure` | How long the policy was in force, in years. 0.5 = six months. |
| `Area` | Area code A (rural) to F (city centre). **Not used**: it is population density cut into six groups. |
| `VehPower` | Power of the car, an ordered category from 4 to 15. |
| `VehAge` | Age of the car in years. |
| `DrivAge` | Age of the driver in years (18 and over). |
| `BonusMalus` | The French no-claims score. Everyone starts at 100. Each claim-free year lowers it, down to a floor of 50. An at-fault claim raises it, up to 350. Under 100 is a bonus, over 100 is a malus (penalty). |
| `VehBrand` | Car brand, anonymised as B1 to B14. |
| `VehGas` | Fuel: Diesel or Regular. |
| `Density` | People per square kilometre in the driver's home town. |
| `Region` | French region (the pre-2016 regions). |

## Claims file: one row per claim (26,444 rows)

| Column | Meaning |
|---|---|
| `IDpol` | Policy ID. |
| `ClaimAmount` | Cost of the claim in euros. |

## Cleaning decisions (all in `src/config.py` and `src/data.py`)

| Decision | Why |
|---|---|
| Cap `Exposure` at 1 year | A few policies show more than one year, which is a recording error for a one-year observation window. |
| Cap `ClaimNb` at 4 | A handful of policies show up to 16 claims, almost certainly data errors. |
| Cap each claim at 100,000 euros | Very large claims are rare and mostly chance. Left in, a few of them would swing the whole model. About 0.16% of claims are capped, but they hold about 18% of the total claim cost. See the README limitations. |

The exposure and claim-count caps are the same ones the scikit-learn documentation uses in its example on this dataset. That example caps claim cost at 200,000 euros per policy; this project uses a tighter 100,000 per claim.
