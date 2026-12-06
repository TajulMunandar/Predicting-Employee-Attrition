"""Central configuration: paths, seeds, column names, CV parameters."""
import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OOF_DIR = ROOT / "oof"
SUB_DIR = ROOT / "submissions"
FOLDS_DIR = ROOT / "folds"
EXPERIMENTS_LOG = ROOT / "experiments.md"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"

for _d in (OOF_DIR, SUB_DIR, FOLDS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- columns
ID_COL = "id"
TARGET = "attrition"
TARGET_MAP = {"No": 0, "Yes": 1}

NUM_COLS = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
    "years_at_company", "total_working_years", "years_since_promotion",
    "num_prior_companies", "commute_minutes", "overtime_hours_per_week",
    "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score",
    "performance_rating", "last_review_score", "perceived_ai_job_risk",
]
CAT_COLS = [
    "gender", "marital_status", "education_level", "department", "job_role", "work_mode",
]
BOOL_COLS = ["uses_ai_tools_at_work"]
RAW_FEATURES = NUM_COLS + CAT_COLS + BOOL_COLS  # 27 predictors

# --------------------------------------------------------------------------- sanity
EXPECTED_TRAIN_ROWS = 699_689
EXPECTED_TEST_ROWS = 299_867
EXPECTED_TEST_ID_RANGE = (699_689, 999_555)

# --------------------------------------------------------------------------- CV / seeds
SEED = 42
N_SPLITS = 5          # fast feature iteration
N_SPLITS_FINAL = 10   # final runs
LGBM_SEEDS = [42, 2026, 777]
N_JOBS = os.cpu_count() or 4

# Feature groups kept after Phase-2 ablation (see experiments.md); default for all models.
BEST_GROUPS: list[str] = []
