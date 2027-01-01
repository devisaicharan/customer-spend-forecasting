"""Single source of truth for paths and modelling constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---- paths ---------------------------------------------------------------
RAW_FILE = ROOT / "data" / "raw" / "Online_Retail.xlsx"
SPLITS_DIR = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---- problem definition --------------------------------------------------
TARGET = "future_spend_30d"
FEATURES = [
    "recency_days",        # days since the customer's last order
    "orders_30d",          # orders in the 30 days before the snapshot
    "spend_30d",           # GBP spent in the 30 days before the snapshot
    "orders_prior_60d",    # orders in the 60 days before that
    "spend_prior_60d",     # GBP spent in those 60 days
    "average_order_90d",   # mean order value over the full 90 days
]
RECENT_FEATURES = ["recency_days", "orders_30d", "spend_30d"]  # smaller candidate

HORIZON_DAYS = 30      # how far ahead we predict
HISTORY_DAYS = 90      # how far back features look
STEP_DAYS = 30         # spacing between snapshots (= horizon -> targets never overlap)
N_TRAIN_SNAPSHOTS = 5
N_VALIDATION_SNAPSHOTS = 2   # the remaining snapshots form the test set
MONEY_DECIMALS = 2

# ---- reference results (used by the regression test) ---------------------
REFERENCE_TEST_METRICS = {"mae": 310.9741588240817, "rmse": 1119.1212103540904, "r2": 0.5179500753132351}
