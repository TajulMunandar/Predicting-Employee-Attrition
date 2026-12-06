# %% [markdown]
# # Kaggle PS S6E12 — Predicting Employee Attrition (Colab, self-contained)
# Mirrors the local `src/` pipeline: shared Stratified K-Fold, leak-free in-fold target
# encoding, shallow LightGBM (x2) / CatBoost / XGBoost, additive one-hot logistic regression,
# optional Tabular ResNet-MLP, honest-CV ensembling.
# Runtime → Change runtime type → **T4 GPU** recommended (XGBoost, CatBoost, MLP use it).
# Paste each `# %%` block into its own Colab cell and run top to bottom.
# Set FINAL = True in CELL 3 for the final 10-fold / 3-seed run.

# %% CELL 1 — install + hardware check
!pip -q install catboost
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no GPU"
import os
print("CPU cores:", os.cpu_count())

# %% CELL 2 — get the data (pick ONE option, comment out the others)
DATA_DIR = "/content/data"
os.makedirs(DATA_DIR, exist_ok=True)

# Option A: Kaggle API (upload kaggle.json first via the Files panel to /content/kaggle.json)
# !mkdir -p ~/.kaggle && cp /content/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# !kaggle competitions download -c playground-series-s6e12 -p /content/data && cd /content/data && unzip -o -q '*.zip'

# Option B: Google Drive (put train.csv, test.csv, sample_submission.csv in a Drive folder)
# from google.colab import drive; drive.mount("/content/drive")
# !cp "/content/drive/MyDrive/kaggle_s6e12/"*.csv /content/data/

# Option C: manual upload (slow for ~150 MB)
# from google.colab import files; up = files.upload()
# for k in up: os.replace(k, f"{DATA_DIR}/{k}")

print(os.listdir(DATA_DIR))

# %% CELL 3 — imports + config
import torch  # import torch before lightgbm/sklearn (avoids OpenMP clashes)
import torch.nn as nn
import copy, time, datetime as dt
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer

OOF_DIR, SUB_DIR = "/content/oof", "/content/submissions"
os.makedirs(OOF_DIR, exist_ok=True); os.makedirs(SUB_DIR, exist_ok=True)
GPU = torch.cuda.is_available()
DEVICE = "cuda" if GPU else "cpu"
N_JOBS = os.cpu_count()

ID_COL, TARGET, TARGET_MAP = "id", "attrition", {"No": 0, "Yes": 1}
NUM_COLS = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
            "years_at_company", "total_working_years", "years_since_promotion", "num_prior_companies",
            "commute_minutes", "overtime_hours_per_week", "business_travel_days_per_year",
            "training_hours", "manager_support_score", "burnout_score", "engagement_score",
            "work_life_balance_score", "performance_rating", "last_review_score", "perceived_ai_job_risk"]
CAT_COLS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode"]
BOOL_COLS = ["uses_ai_tools_at_work"]
RAW_FEATURES = NUM_COLS + CAT_COLS + BOOL_COLS

SEED = 42
FINAL = True            # False: quick 5-fold / 1 seed.  True: 10-fold / 3 seeds for the final submission
N_SPLITS = 10 if FINAL else 5
SEEDS = [42, 2026, 777] if FINAL else [42]
# LightGBM runs on CPU: free Colab has only 2 cores, where one 10-fold LGBM pass takes ~1 h.
# There it gets 1 seed; with more cores (Colab Pro / local) it gets all seeds.
LGBM_SEEDS = SEEDS if (os.cpu_count() or 2) >= 8 else SEEDS[:1]
CB_SEEDS = SEEDS[:1]    # CatBoost is still unproven here: 1 seed until it earns blend weight
RUN_PLAIN_LGBM = False  # local 5-fold run: plain LGBM got blend weight 0 (rank corr 0.9989 with XGB)
RUN_MLP = False         # first Colab run: MLP got ~0 blend weight
# Phase-2 result on local CV: every hand-made feature group scored <= raw features,
# so the default is raw. "num_te" (in-fold TE of every numeric value) is the one exception:
# it is trained as a separate LightGBM model ("lgbm_te") for ensemble diversity.
GROUPS = []

# The data is close to ADDITIVE: shallower trees score better at every step. Local fold-0 AUC,
# LGBM lr=0.05:  leaves 63 0.83529 | 7 0.83590 | 5 0.83606 | 4 0.83609 | 3 0.83622 | 2 (stumps) 0.83563
#   leaves 3 + num_te 0.83650 (best single).  A linear model on one-hot values gets 0.83515.
# So leaves=3 (at most 2-feature interactions). XGB depth 2 / CatBoost depth 3 follow the same
# logic but were not swept locally: if time allows, try XGB 2 vs 3 and CatBoost 3 vs 4.
# Shallow LGBM is slow on Colab's 2 CPU cores (~4.7k rounds at lr 0.05); keep lr at 0.05.
LGBM_LEAVES = 3
LGBM_LR = 0.05
XGB_DEPTH = 2
CB_DEPTH = 3
print("device:", DEVICE, "| FINAL:", FINAL, "| folds:", N_SPLITS, "| seeds:", SEEDS)

# %% CELL 4 — load data (downcast) + shared folds
def downcast(df):
    for c in df.columns:
        if pd.api.types.is_bool_dtype(df[c]): df[c] = df[c].astype(np.int8)
        elif pd.api.types.is_integer_dtype(df[c]): df[c] = pd.to_numeric(df[c], downcast="integer")
        elif pd.api.types.is_float_dtype(df[c]): df[c] = df[c].astype(np.float32)
    return df

train_raw = pd.read_csv(f"{DATA_DIR}/train.csv")
test_raw = pd.read_csv(f"{DATA_DIR}/test.csv")
assert len(train_raw) == 699_689 and len(test_raw) == 299_867
y = train_raw[TARGET].map(TARGET_MAP).to_numpy(np.int8)
test_ids = test_raw[ID_COL].to_numpy()
train = downcast(train_raw[RAW_FEATURES].copy()); test = downcast(test_raw[RAW_FEATURES].copy())
del train_raw, test_raw
for c in CAT_COLS:
    dtype = pd.CategoricalDtype(sorted(set(train[c]) | set(test[c])))
    train[c], test[c] = train[c].astype(dtype), test[c].astype(dtype)

def get_folds(n_splits, seed=SEED):
    path = f"{OOF_DIR}/folds_k{n_splits}_s{seed}.npy"
    if os.path.exists(path): return np.load(path)
    f = np.full(len(y), -1, np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        f[va] = k
    np.save(path, f); return f

print(train.shape, test.shape, "pos_rate", round(y.mean(), 6))

# %% CELL 5 — feature groups (target-free, on train+test) + leak-free in-fold TE
TE_KEY = "tekey_"  # encode-only keys: target-encoded in-fold then dropped

def fe_wellbeing(d):
    ai = d.uses_ai_tools_at_work.astype(np.float32)
    return {"net_wellbeing_index": d.engagement_score + d.manager_support_score + d.work_life_balance_score - d.burnout_score,
            "overtime_burnout_product": d.overtime_hours_per_week * d.burnout_score,
            "ai_anxiety_ratio": d.perceived_ai_job_risk / (d.engagement_score + 1.0),
            "ai_unequipped_risk": d.perceived_ai_job_risk * (1.0 - ai)}

def fe_compensation(d):
    inc = d.monthly_income.astype(np.float32)
    return {"income_per_overtime": inc / (d.overtime_hours_per_week + 1.0),
            "real_value_hike": inc * d.salary_hike_pct / 100.0,
            "income_to_age_ratio": inc / (d.age + 1.0)}

def fe_groupdev(d):
    inc, out = d.monthly_income.astype(np.float32), {}
    for name, keys in (("lvl", ["job_level"]), ("role_mode", ["job_role", "work_mode"])):
        g = inc.groupby([d[k] for k in keys], observed=True)
        m, s = g.transform("mean"), g.transform("std").fillna(0)
        out[f"income_dev_{name}"], out[f"income_z_{name}"] = inc - m, (inc - m) / (s + 1e-6)
    return out

def fe_career(d):
    return {"promotion_stagnation_ratio": d.years_since_promotion / (d.years_at_company + 1.0),
            "company_loyalty_ratio": d.years_at_company / (d.total_working_years + 1.0),
            "tenure_diff": d.total_working_years - d.years_at_company}

def fe_anomaly(d):
    return {"flag_impossible_tenure": (d.years_at_company > d.total_working_years).astype(np.int8),
            "flag_impossible_promo": (d.years_since_promotion > d.years_at_company).astype(np.int8),
            "flag_impossible_experience": (d.total_working_years > d.age - 15).astype(np.int8)}

def fe_freq(d):
    return {f"freq_{c}": d[c].map(d[c].value_counts()).astype(np.float32)
            for c in ["monthly_income", "age", "overtime_hours_per_week", "job_role"]}

def _rma(d):
    return (d.job_role.astype(str) + "_" + d.work_mode.astype(str) + "_"
            + d.uses_ai_tools_at_work.astype(bool).astype(str)).astype("category")

FEATURE_GROUPS = {
    "wellbeing": fe_wellbeing, "compensation": fe_compensation, "groupdev": fe_groupdev,
    "career": fe_career, "anomaly": fe_anomaly, "freq": fe_freq,
    "role_mode_ai": lambda d: {"role_mode_ai": _rma(d)},
    "role_mode_ai_te": lambda d: {TE_KEY + "role_mode_ai": _rma(d)},
    "num_te": lambda d: {TE_KEY + c: d[c].astype("category") for c in NUM_COLS},
}
TE_COLS_BY_GROUP = {"role_mode_ai": ["role_mode_ai"], "role_mode_ai_te": [TE_KEY + "role_mode_ai"],
                    "num_te": [TE_KEY + c for c in NUM_COLS]}

def build_features(groups):
    full = pd.concat([train, test], ignore_index=True)
    new = {}
    for g in groups: new.update(FEATURE_GROUPS[g](full))
    if new:
        nd = pd.DataFrame(new)
        for c in nd.columns:
            if pd.api.types.is_float_dtype(nd[c]): nd[c] = nd[c].astype(np.float32)
        full = pd.concat([full, nd], axis=1)
    cats = [c for c in full.columns if isinstance(full[c].dtype, pd.CategoricalDtype) and not c.startswith(TE_KEY)]
    te = [c for g in groups for c in TE_COLS_BY_GROUP.get(g, [])]
    n = len(train)
    return full.iloc[:n].reset_index(drop=True), full.iloc[n:].reset_index(drop=True), cats, te

def _smoothed(keys, yy, prior, m):
    st = pd.DataFrame({"k": keys.to_numpy(), "y": yy}).groupby("k", observed=True)["y"].agg(["sum", "count"])
    return (st["sum"] + prior * m) / (st["count"] + m)

def target_encode_in_fold(tr_keys, y_tr, apply_keys, n_inner=5, m=20.0, seed=SEED):
    """Train-fold rows get inner-OOF encodings; val/test use stats from the full train fold."""
    prior = float(y_tr.mean()); tr_enc = np.empty(len(tr_keys), np.float32)
    for a, b in StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr):
        tr_enc[b] = tr_keys.iloc[b].map(_smoothed(tr_keys.iloc[a], y_tr[a], prior, m)).astype(np.float32).fillna(prior).to_numpy()
    full_m = _smoothed(tr_keys, y_tr, prior, m)
    return tr_enc, [k.map(full_m).astype(np.float32).fillna(prior).to_numpy() for k in apply_keys]

def add_te(X_tr, X_va, X_te, y_tr, te_cols, seed):
    if not te_cols: return X_tr, X_va, X_te
    enc = {"tr": {}, "va": {}, "te": {}}
    for c in te_cols:
        a, (b, t) = target_encode_in_fold(X_tr[c], y_tr, [X_va[c], X_te[c]], seed=seed)
        nm = "te_" + c.removeprefix(TE_KEY)
        enc["tr"][nm], enc["va"][nm], enc["te"][nm] = a, b, t
    keys = [c for c in te_cols if c.startswith(TE_KEY)]
    return tuple(pd.concat([X.drop(columns=keys), pd.DataFrame(enc[p], index=X.index)], axis=1)
                 for X, p in ((X_tr, "tr"), (X_va, "va"), (X_te, "te")))

# %% CELL 6 — generic CV runner (artifacts: oof/<name>_oof.npy, oof/<name>_test.npy)
LOG = []

def auc(a, b): return float(roc_auc_score(a, b))

def write_submission(preds, name):
    sample = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")
    sub = pd.DataFrame({ID_COL: test_ids, TARGET: np.asarray(preds, np.float64)})
    assert sub.shape == (299_867, 2) and (sub[ID_COL].values == sample[ID_COL].values).all()
    assert sub[TARGET].notna().all() and sub[TARGET].between(0, 1).all()
    path = f"{SUB_DIR}/{name}.csv"; sub.to_csv(path, index=False)
    print("[submission]", path, sub.shape); return path

def run_cv(name, fit_predict, groups=GROUPS, n_splits=N_SPLITS, seeds=SEEDS, use_te=True,
           prepare=None, save=True, sub=True):
    t0 = time.time()
    X, X_test, cats, te = build_features(groups)
    if not use_te: te = []
    if prepare: X, X_test, cats = prepare(X, X_test, cats)
    folds = get_folds(n_splits)
    oof, tst = np.zeros(len(X)), np.zeros(len(X_test))
    for seed in seeds:
        oof_s, tst_s = np.zeros(len(X)), np.zeros(len(X_test))
        for k in range(n_splits):
            tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            X_tr, X_va, X_te = add_te(X.iloc[tr], X.iloc[va], X_test, y[tr], te, seed)
            t = time.time()
            p_va, p_te, info = fit_predict(X_tr, y[tr], X_va, y[va], X_te, cats, seed)
            oof_s[va] = p_va; tst_s += p_te / n_splits
            print(f"  seed={seed} fold={k} auc={auc(y[va], p_va):.6f} {info} [{time.time()-t:.0f}s]")
        print(f"[seed {seed}] OOF AUC={auc(y, oof_s):.6f}")
        oof += oof_s / len(seeds); tst += tst_s / len(seeds)
    pf = [auc(y[folds == k], oof[folds == k]) for k in range(n_splits)]
    score = auc(y, oof)
    print(f"{name}: OVERALL OOF AUC = {score:.6f} (fold std {np.std(pf):.6f}) [{(time.time()-t0)/60:.1f} min]")
    LOG.append({"time": dt.datetime.now().strftime("%H:%M"), "model": name, "groups": ",".join(groups) or "raw",
                "folds": n_splits, "seeds": ",".join(map(str, seeds)), "oof_auc": round(score, 6)})
    if save:
        np.save(f"{OOF_DIR}/{name}_oof.npy", oof.astype(np.float32))
        np.save(f"{OOF_DIR}/{name}_test.npy", tst.astype(np.float32))
        with open(f"{OOF_DIR}/{name}.nsplits", "w") as f: f.write(str(n_splits))  # ensemble checks this
        if sub: write_submission(tst, name)
    return score

# %% CELL 7 — Model 1: LightGBM, shallow (CPU; pip LightGBM on Colab has no CUDA build)
def lgbm_fit(X_tr, y_tr, X_va, y_va, X_te, cats, seed, lr=LGBM_LR, leaves=LGBM_LEAVES):
    params = dict(objective="binary", metric="auc", learning_rate=lr, num_leaves=leaves, min_child_samples=100,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
                  cat_smooth=10.0, cat_l2=10.0, n_jobs=N_JOBS, seed=seed, verbose=-1)
    dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cats)
    dva = lgb.Dataset(X_va, y_va, reference=dtr, categorical_feature=cats)
    # shallow trees + small lr need many rounds: 30k cap, patient early stopping
    m = lgb.train(params, dtr, 30000, valid_sets=[dva], callbacks=[lgb.early_stopping(300, verbose=False)])
    return m.predict(X_va, num_iteration=m.best_iteration), m.predict(X_te, num_iteration=m.best_iteration), f"it={m.best_iteration}"

if RUN_PLAIN_LGBM:
    run_cv("lgbm", lgbm_fit, seeds=LGBM_SEEDS)

# %% CELL 7b — Model 1b: LightGBM + in-fold TE of every numeric value (best single model)
# Local 5-fold OOF: 0.836479 (plain leaves-3 LGBM 0.836148); blend weight 0.50.
run_cv("lgbm_te", lgbm_fit, groups=["num_te"], seeds=LGBM_SEEDS)

# %% CELL 8 — Model 2: CatBoost (GPU if available; native cats + categorical copies of numerics)
NUM_AS_CAT = ["monthly_income", "overtime_hours_per_week", "salary_hike_pct",
              "total_working_years", "years_at_company", "age"]

def cb_prepare(X, X_test, cats):
    n, full = len(X), pd.concat([X, X_test], ignore_index=True)
    cats = list(cats) + [c for c in full.columns if c.startswith(TE_KEY)]  # CatBoost encodes keys natively
    for c in cats: full[c] = full[c].cat.codes.astype(np.int32)
    for c in NUM_AS_CAT:
        full[c + "_cat"] = pd.factorize(full[c])[0].astype(np.int32); cats.append(c + "_cat")
    return full.iloc[:n].reset_index(drop=True), full.iloc[n:].reset_index(drop=True), cats

def cb_fit(X_tr, y_tr, X_va, y_va, X_te, cats, seed):
    m = CatBoostClassifier(loss_function="Logloss", eval_metric="AUC", iterations=15000, learning_rate=0.08,
                           depth=CB_DEPTH, l2_leaf_reg=5.0, random_strength=1.0, bootstrap_type="Bernoulli",
                           subsample=0.8, border_count=254, one_hot_max_size=4,
                           max_ctr_complexity=2 if GPU else 1,
                           task_type="GPU" if GPU else "CPU", thread_count=N_JOBS, random_seed=seed,
                           early_stopping_rounds=300, use_best_model=True, verbose=0, allow_writing_files=False)
    m.fit(Pool(X_tr, y_tr, cat_features=cats), eval_set=Pool(X_va, y_va, cat_features=cats))
    return (m.predict_proba(Pool(X_va, cat_features=cats))[:, 1],
            m.predict_proba(Pool(X_te, cat_features=cats))[:, 1], f"it={m.get_best_iteration()}")

run_cv("catboost", cb_fit, use_te=False, prepare=cb_prepare, seeds=CB_SEEDS)

# %% CELL 9 — Model 3: XGBoost, shallow (CUDA if available)
def xgb_fit(X_tr, y_tr, X_va, y_va, X_te, cats, seed, lr=0.05):
    params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device=DEVICE,
                  learning_rate=lr, max_depth=XGB_DEPTH, min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                  reg_alpha=2.0, reg_lambda=10.0, max_bin=256, max_cat_to_onehot=4, nthread=N_JOBS, seed=seed)
    dtr = xgb.DMatrix(X_tr, y_tr, enable_categorical=True)
    dva = xgb.DMatrix(X_va, y_va, enable_categorical=True)
    dte = xgb.DMatrix(X_te, enable_categorical=True)
    b = xgb.train(params, dtr, 30000, evals=[(dva, "val")], early_stopping_rounds=300, verbose_eval=False)
    r = (0, b.best_iteration + 1)
    return b.predict(dva, iteration_range=r), b.predict(dte, iteration_range=r), f"it={b.best_iteration}"

run_cv("xgb", xgb_fit)  # local 5-fold OOF 0.836190, blend weight 0.33

# %% CELL 9b — Model 3b: XGBoost depth 2 + in-fold TE of every numeric value (new; diversity)
run_cv("xgb_te", xgb_fit, groups=["num_te"])

# %% CELL 10 — Model 4: additive logistic regression on one-hot of every raw value
# A purely additive model (no interactions) scores close to the GBDTs but errs differently
# (rank corr ~0.987), so it adds diversity to the blend. Local fold-0 check (rank blends):
#   LGBM leaves 7 0.83590 + 35% LR -> 0.83635;  leaves 3 + num_te 0.83650 + 25% LR -> 0.83661
#   leaves 3 + leaves 4 num_te + LR (0.35/0.3/0.35) -> 0.83665
# Keep it simple: binning monthly_income or adding pairwise interactions both scored LOWER.
# Deterministic, so one seed is enough.
from sklearn.preprocessing import OneHotEncoder

def lr_fit(X_tr, y_tr, X_va, y_va, X_te, cats, seed, C=0.05, min_freq=100):
    S = lambda X: X.astype(str)  # every value (numeric too) becomes its own category
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq)
    A = enc.fit_transform(S(X_tr))  # fit on the training fold only
    m = LogisticRegression(C=C, max_iter=4000).fit(A, y_tr)
    return (m.predict_proba(enc.transform(S(X_va)))[:, 1],
            m.predict_proba(enc.transform(S(X_te)))[:, 1], f"cols={A.shape[1]}")

run_cv("lr", lr_fit, groups=[], use_te=False, seeds=[42])

# %% CELL 11 — (optional) Model 5: Tabular ResNet-MLP (QuantileTransformer + entity embeddings)
# The first Colab run gave the MLP ~0 blend weight (slot 2 came out rank-identical to slot 1),
# so this cell is optional. Skip it to save GPU time; the ensemble uses it only if it exists.
class ResBlock(nn.Module):
    def __init__(s, d, p):
        super().__init__()
        s.f = nn.Sequential(nn.BatchNorm1d(d), nn.SiLU(), nn.Linear(d, d),
                            nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(p), nn.Linear(d, d))
    def forward(s, x): return x + s.f(x)

class TabResNet(nn.Module):
    def __init__(s, n_num, cards, d=256, n_blocks=3, p=0.15):
        super().__init__()
        s.embs = nn.ModuleList(nn.Embedding(c + 1, min(16, (c + 1) // 2 + 1)) for c in cards)
        s.inp = nn.Linear(n_num + sum(e.embedding_dim for e in s.embs), d)
        s.blocks = nn.Sequential(*[ResBlock(d, p) for _ in range(n_blocks)])
        s.head = nn.Sequential(nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(p), nn.Linear(d, 1))
    def forward(s, xn, xc):
        z = torch.cat([xn] + [e(xc[:, i]) for i, e in enumerate(s.embs)], 1)
        return s.head(s.blocks(s.inp(z))).squeeze(1)

@torch.no_grad()
def nn_predict(model, xn, xc, bs=65536):
    model.eval()
    return torch.cat([torch.sigmoid(model(xn[i:i+bs], xc[i:i+bs])) for i in range(0, len(xn), bs)]).cpu().numpy()

def mlp_fit(X_tr, y_tr, X_va, y_va, X_te, cats, seed, epochs=15, bs=2048, lr=2e-3):
    torch.manual_seed(seed)
    nums = [c for c in X_tr.columns if c not in cats]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=seed)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE)
    xn_tr = T(qt.fit_transform(X_tr[nums].to_numpy(np.float32)).astype(np.float32))  # fit on train fold only
    xn_va = T(qt.transform(X_va[nums].to_numpy(np.float32)).astype(np.float32))
    xn_te = T(qt.transform(X_te[nums].to_numpy(np.float32)).astype(np.float32))
    C_ = lambda X: T(np.stack([X[c].cat.codes.to_numpy() + 1 for c in cats], 1).astype(np.int64))
    xc_tr, xc_va, xc_te = C_(X_tr), C_(X_va), C_(X_te)
    yt = T(y_tr.astype(np.float32))
    model = TabResNet(len(nums), [len(X_tr[c].cat.categories) for c in cats]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    steps = (len(yt) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    loss_fn, best = nn.BCEWithLogitsLoss(), (-1, None, -1)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(yt), device=DEVICE)
        for i in range(steps):
            idx = perm[i*bs:(i+1)*bs]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(xn_tr[idx], xc_tr[idx]), yt[idx]).backward()
            opt.step(); sched.step()
        a = roc_auc_score(y_va, nn_predict(model, xn_va, xc_va))
        if a > best[0]: best = (a, copy.deepcopy(model.state_dict()), ep)
    model.load_state_dict(best[1])
    return nn_predict(model, xn_va, xc_va), nn_predict(model, xn_te, xc_te), f"ep={best[2]}"

if RUN_MLP:
    run_cv("mlp", mlp_fit)

# %% CELL 12 — Ensemble: 2 final submission slots (Kaggle lets you select 2)
#   SLOT 1  all models (shallow GBDTs + additive LR [+ MLP]), best OOF-fitted method
#   SLOT 2  same models, plain rank average (no fitted weights: a robust second opinion)
# Every fitted candidate is scored by honest outer CV on the shared folds (fit weights on
# K-1 folds of OOF, score the held-out fold); the winner is refit on all OOF rows.
# Only models whose artifacts exist (from THIS run's fold split) are used.
WANTED = ["lgbm", "lgbm_te", "catboost", "xgb", "xgb_te", "lr", "mlp"]
ENS_SPLITS = N_SPLITS  # must match the folds used to train the models

def _trained_on(n):
    p = f"{OOF_DIR}/{n}.nsplits"
    return int(open(p).read()) if os.path.exists(p) else None

MODELS = [n for n in WANTED if os.path.exists(f"{OOF_DIR}/{n}_test.npy") and _trained_on(n) == ENS_SPLITS]
skipped = [n for n in WANTED if os.path.exists(f"{OOF_DIR}/{n}_test.npy") and n not in MODELS]
print("models in blend:", MODELS, "| skipped (other fold split):", skipped)
folds = get_folds(ENS_SPLITS)

def fast_auc(yy, s):
    """Mann-Whitney AUC via one argsort; used inside the optimisers only."""
    r = np.empty(len(s)); r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    pos = yy == 1; n_pos = float(pos.sum())
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(yy) - n_pos)))

def _norm(w):
    w = np.abs(w); return w / w.sum() if w.sum() > 0 else np.full_like(w, 1 / len(w))

class Mean:
    def fit(s, P, yy): return None
    def apply(s, P, w): return P.mean(1)
class NelderMead:
    def fit(s, P, yy):
        m = P.shape[1]
        r = minimize(lambda w: -fast_auc(yy, P @ _norm(w)), np.full(m, 1 / m), method="Nelder-Mead",
                     options={"maxiter": 40 * m, "xatol": 1e-3, "fatol": 1e-6})
        return _norm(r.x)
    def apply(s, P, w): return P @ w
class HillClimb:
    def fit(s, P, yy, steps=25):
        m = P.shape[1]; c = np.zeros(m); c[np.argmax([fast_auc(yy, P[:, j]) for j in range(m)])] = 1
        best = fast_auc(yy, P @ (c / c.sum()))
        for _ in range(steps):
            tr = [fast_auc(yy, P @ ((c + np.eye(m)[j]) / (c.sum() + 1))) for j in range(m)]
            j = int(np.argmax(tr))
            if tr[j] <= best + 1e-7: break
            c[j] += 1; best = tr[j]
        return c / c.sum()
    def apply(s, P, w): return P @ w
class LogitStack:
    """Level-2 logistic regression on logit(p): can also give negative weights."""
    def fit(s, P, yy):
        return LogisticRegression(C=1.0, max_iter=1000).fit(logit(np.clip(P, 1e-6, 1 - 1e-6)), yy)
    def apply(s, P, m): return m.predict_proba(logit(np.clip(P, 1e-6, 1 - 1e-6)))[:, 1]

CANDS = {"rank_mean": (Mean(), "rank"), "raw_nelder_mead": (NelderMead(), "raw"),
         "rank_nelder_mead": (NelderMead(), "rank"), "rank_hill_climb": (HillClimb(), "rank"),
         "logit_stack": (LogitStack(), "raw")}
SLOT1_METHODS = ["raw_nelder_mead", "rank_nelder_mead", "rank_hill_climb", "logit_stack"]
SLOT2_METHODS = ["rank_mean"]
rk = lambda M: np.column_stack([rankdata(M[:, j]) / len(M) for j in range(M.shape[1])])
per_fold = lambda p: float(np.mean([auc(y[folds == k], p[folds == k]) for k in range(ENS_SPLITS)]))

def blend(names, methods, out_name):
    oof_raw = np.column_stack([np.load(f"{OOF_DIR}/{n}_oof.npy").astype(np.float64) for n in names])
    tst_raw = np.column_stack([np.load(f"{OOF_DIR}/{n}_test.npy").astype(np.float64) for n in names])
    oof_rank, tst_rank = rk(oof_raw), rk(tst_raw)
    print(f"\n===== {out_name}: {names}")
    singles = {n: per_fold(oof_raw[:, j]) for j, n in enumerate(names)}
    for n, v in singles.items(): print(f"  single {n:<10s} per-fold AUC {v:.6f}")
    print(pd.DataFrame(oof_rank, columns=names).corr().round(4))
    res = {}
    for key in methods:
        b, space = CANDS[key]
        P = oof_rank if space == "rank" else oof_raw
        out = np.zeros(len(y))
        for k in range(ENS_SPLITS):
            tr, va = folds != k, folds == k
            out[va] = b.apply(P[va], b.fit(P[tr], y[tr]))
        res[key] = per_fold(out)
        print(f"  honest CV {key:<18s} {res[key]:.6f}")
    best = max(res, key=res.get); b, space = CANDS[best]
    P, PT = (oof_rank, tst_rank) if space == "rank" else (oof_raw, tst_raw)
    params = b.fit(P, y)
    final = b.apply(PT, params)
    if space == "rank": final = rankdata(final) / len(final)
    if isinstance(params, np.ndarray): print("  weights:", dict(zip(names, np.round(params, 3))))
    bs = max(singles, key=singles.get)
    print(f"  selected {best}: honest CV {res[best]:.6f} (best single {bs} {singles[bs]:.6f}, "
          f"gain {res[best] - singles[bs]:+.6f})")
    return write_submission(np.clip(final, 0, 1), f"{out_name}_{best}"), best, res[best]

slot1 = blend(MODELS, SLOT1_METHODS, "final1_all_fitted")
slot2 = blend(MODELS, SLOT2_METHODS, "final2_all_rank_mean")
s1 = pd.read_csv(slot1[0])[TARGET]; s2 = pd.read_csv(slot2[0])[TARGET]
print(f"\nSLOT 1 (fitted weights)  {slot1[1]:<18s} honest CV {slot1[2]:.6f}  -> {slot1[0]}")
print(f"SLOT 2 (rank mean)       {slot2[1]:<18s} honest CV {slot2[2]:.6f}  -> {slot2[0]}")
print(f"spearman slot1 vs slot2: {s1.corr(s2, method='spearman'):.5f}  (1.00000 = same AUC, slot wasted)")
display(pd.DataFrame(LOG))

# %% CELL 13 — download both final submissions (or submit with the Kaggle API)
from google.colab import files
for p in (slot1[0], slot2[0]): files.download(p)
# !kaggle competitions submit -c playground-series-s6e12 -f {slot1[0]} -m "slot1 all models {slot1[1]}"
# !kaggle competitions submit -c playground-series-s6e12 -f {slot2[0]} -m "slot2 rank mean"
# Then on Kaggle: Submissions -> select these two as your final submissions.
