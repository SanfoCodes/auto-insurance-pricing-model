"""Settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# The two source files, published with the CASdatasets R package.
SOURCE = "https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/"
FILES = {"freMTPL2freq": "freMTPL2freq.rda", "freMTPL2sev": "freMTPL2sev.rda"}

SEED = 42
TEST_SIZE = 0.20

# Data handling choices, the same ones commonly used with this dataset.
MAX_CLAIMS = 4            # a handful of policies report 5 to 16 claims; treated as data errors
MAX_EXPOSURE = 1.0        # exposure is the share of a year the policy was in force
MAX_CLAIM_AMOUNT = 100_000  # very large claims are capped so a few cases do not drive the model
