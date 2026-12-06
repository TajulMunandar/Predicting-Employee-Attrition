"""Data loading + feature engineering.

Feature groups are toggled by name so every group can be ablated against OOF ROC-AUC
(see experiments.md). Target-free, transductive statistics (frequency counts, group
means/std of features) are computed on train+test combined. Anything that touches the
target (target encoding) is NOT computed here: build_features() only returns the
column names to encode, and the training loop fits the encoding inside each fold via
target_encode_in_fold().
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import config as C

EPS = 1.0  # denominator offset used throughout the spec


# =========================================================================== loading
def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype(np.int8)
        elif pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
    return df


def load_data():
    """Return (train_X, test_X, y, test_ids). Categoricals share one category set."""
    train = pd.read_csv(C.TRAIN_PATH)
    test = pd.read_csv(C.TEST_PATH)
    assert len(train) == C.EXPECTED_TRAIN_ROWS, len(train)
    assert len(test) == C.EXPECTED_TEST_ROWS, len(test)

    y = train[C.TARGET].map(C.TARGET_MAP)
    assert y.notna().all(), "unmapped target labels"
    y = y.to_numpy(np.int8)
    test_ids = test[C.ID_COL].to_numpy()

    train = _downcast(train[C.RAW_FEATURES].copy())
    test = _downcast(test[C.RAW_FEATURES].copy())

    for c in C.CAT_COLS:
        cats = sorted(set(train[c].unique()) | set(test[c].unique()))
        dtype = pd.CategoricalDtype(cats)
        train[c] = train[c].astype(dtype)
        test[c] = test[c].astype(dtype)
    return train, test, y, test_ids


# =========================================================================== groups
def fe_wellbeing(df: pd.DataFrame) -> dict:
    ai = df["uses_ai_tools_at_work"].astype(np.float32)
    return {
        "net_wellbeing_index": df["engagement_score"] + df["manager_support_score"]
        + df["work_life_balance_score"] - df["burnout_score"],
        "overtime_burnout_product": df["overtime_hours_per_week"] * df["burnout_score"],
        "ai_anxiety_ratio": df["perceived_ai_job_risk"] / (df["engagement_score"] + EPS),
        "ai_unequipped_risk": df["perceived_ai_job_risk"] * (1.0 - ai),
    }


def fe_compensation(df: pd.DataFrame) -> dict:
    inc = df["monthly_income"].astype(np.float32)
    return {
        "income_per_overtime": inc / (df["overtime_hours_per_week"] + EPS),
        "real_value_hike": inc * (df["salary_hike_pct"] / 100.0),
        "income_to_age_ratio": inc / (df["age"] + EPS),
    }


def fe_group_deviation(df: pd.DataFrame) -> dict:
    """monthly_income deviation from its group mean, raw and z-scored (target-free)."""
    inc = df["monthly_income"].astype(np.float32)
    out = {}
    for name, keys in (("lvl", ["job_level"]), ("role_mode", ["job_role", "work_mode"])):
        g = inc.groupby([df[k] for k in keys], observed=True)
        mean = g.transform("mean")
        std = g.transform("std").fillna(0.0)
        out[f"income_dev_{name}"] = inc - mean
        out[f"income_z_{name}"] = (inc - mean) / (std + 1e-6)
    return out


def fe_career(df: pd.DataFrame) -> dict:
    return {
        "promotion_stagnation_ratio": df["years_since_promotion"] / (df["years_at_company"] + EPS),
        "company_loyalty_ratio": df["years_at_company"] / (df["total_working_years"] + EPS),
        "tenure_diff": df["total_working_years"] - df["years_at_company"],
    }


def fe_anomaly(df: pd.DataFrame) -> dict:
    """Synthetic-generation artifacts kept as indicators (never clipped/dropped)."""
    return {
        "flag_impossible_tenure": (df["years_at_company"] > df["total_working_years"]).astype(np.int8),
        "flag_impossible_promo": (df["years_since_promotion"] > df["years_at_company"]).astype(np.int8),
        "flag_impossible_experience": (df["total_working_years"] > df["age"] - 15).astype(np.int8),
    }


FREQ_COLS = ["monthly_income", "age", "overtime_hours_per_week", "job_role"]


def fe_frequency(df: pd.DataFrame) -> dict:
    return {f"freq_{c}": df[c].map(df[c].value_counts()).astype(np.float32) for c in FREQ_COLS}


def fe_role_mode_ai(df: pd.DataFrame) -> dict:
    s = (df["job_role"].astype(str) + "_" + df["work_mode"].astype(str) + "_"
         + df["uses_ai_tools_at_work"].astype(bool).astype(str))
    return {"role_mode_ai": s.astype("category")}


# Columns prefixed TE_KEY_PREFIX are encoding keys only: the training loop target-encodes
# them inside each fold and then drops the key (the model never sees the raw key).
TE_KEY_PREFIX = "tekey_"


def fe_role_mode_ai_te(df: pd.DataFrame) -> dict:
    return {TE_KEY_PREFIX + "role_mode_ai": fe_role_mode_ai(df)["role_mode_ai"]}


def fe_num_te(df: pd.DataFrame) -> dict:
    """Every numeric value as a category key -> in-fold TE (captures non-monotone,
    value-specific artifacts of the synthetic generator)."""
    return {TE_KEY_PREFIX + c: df[c].astype("category") for c in C.NUM_COLS}


FEATURE_GROUPS = {
    "wellbeing": fe_wellbeing,
    "compensation": fe_compensation,
    "groupdev": fe_group_deviation,
    "career": fe_career,
    "anomaly": fe_anomaly,
    "freq": fe_frequency,
    "role_mode_ai": fe_role_mode_ai,        # native categorical + in-fold TE
    "role_mode_ai_te": fe_role_mode_ai_te,  # in-fold TE only
    "num_te": fe_num_te,                    # in-fold TE of each numeric value
}
# columns that the training loop must target-encode inside each fold
TE_COLS_BY_GROUP = {
    "role_mode_ai": ["role_mode_ai"],
    "role_mode_ai_te": [TE_KEY_PREFIX + "role_mode_ai"],
    "num_te": [TE_KEY_PREFIX + c for c in C.NUM_COLS],
}


def build_features(train: pd.DataFrame, test: pd.DataFrame, groups: list[str]):
    """Apply feature groups on train+test combined (target-free only).

    Returns X_train, X_test, cat_cols, te_cols.
    """
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}; valid: {list(FEATURE_GROUPS)}")

    n_tr = len(train)
    full = pd.concat([train, test], axis=0, ignore_index=True)
    new = {}
    for g in groups:
        new.update(FEATURE_GROUPS[g](full))
    if new:
        new_df = pd.DataFrame(new, index=full.index)
        for c in new_df.columns:
            if pd.api.types.is_float_dtype(new_df[c]):
                new_df[c] = new_df[c].astype(np.float32)
        full = pd.concat([full, new_df], axis=1)

    cat_cols = [c for c in full.columns if isinstance(full[c].dtype, pd.CategoricalDtype)
                and not c.startswith(TE_KEY_PREFIX)]
    te_cols = [c for g in groups for c in TE_COLS_BY_GROUP.get(g, [])]
    X_train = full.iloc[:n_tr].reset_index(drop=True)
    X_test = full.iloc[n_tr:].reset_index(drop=True)
    return X_train, X_test, cat_cols, te_cols


# =========================================================================== in-fold TE
def _smoothed_means(keys: pd.Series, y: np.ndarray, prior: float, smoothing: float) -> pd.Series:
    stats = pd.DataFrame({"k": keys.to_numpy(), "y": y}).groupby("k", observed=True)["y"].agg(["sum", "count"])
    return (stats["sum"] + prior * smoothing) / (stats["count"] + smoothing)


def target_encode_in_fold(
    tr_keys: pd.Series,
    y_tr: np.ndarray,
    apply_keys: list[pd.Series],
    n_inner: int = 5,
    smoothing: float = 20.0,
    seed: int = C.SEED,
):
    """Leak-free smoothed target encoding.

    tr_keys / y_tr: the training fold only. The training-fold encoding is itself
    produced out-of-fold (inner K-fold) so the model never sees a row's own label
    in its feature. apply_keys (validation fold, test) are encoded with stats fit on
    the full training fold. Unseen keys fall back to the training-fold prior.
    """
    prior = float(y_tr.mean())
    tr_enc = np.empty(len(tr_keys), dtype=np.float32)
    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    for in_tr, in_va in skf.split(np.zeros(len(y_tr)), y_tr):
        m = _smoothed_means(tr_keys.iloc[in_tr], y_tr[in_tr], prior, smoothing)
        tr_enc[in_va] = tr_keys.iloc[in_va].map(m).astype(np.float32).fillna(prior).to_numpy()

    m_full = _smoothed_means(tr_keys, y_tr, prior, smoothing)
    applied = [k.map(m_full).astype(np.float32).fillna(prior).to_numpy() for k in apply_keys]
    return tr_enc, applied
