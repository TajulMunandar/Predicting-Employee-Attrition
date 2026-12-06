"""Model 2: CatBoost with native categorical handling.

CatBoost's ordered target statistics already encode categoricals leak-free, so the
runner's manual target encoding is disabled here. High-cardinality numeric columns get
an extra categorical copy (`<col>_cat`, integer-coded: equivalent to casting to string
but far lighter in memory) so CatBoost can also learn per-value target statistics.

Run with the venv interpreter (CatBoost lives there):
    .venv/Scripts/python.exe src/train_catboost.py
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

import config as C
from features import TE_KEY_PREFIX
from runner import FoldData, base_parser, run_cv

NUM_AS_CAT = ["monthly_income", "overtime_hours_per_week", "salary_hike_pct",
              "total_working_years", "years_at_company", "age"]


def prepare(X, X_test, cat_cols):
    """Target-free: integer-code categoricals and add categorical copies of numerics."""
    n = len(X)
    full = pd.concat([X, X_test], ignore_index=True)
    # encode-only keys (tekey_*) are used natively here: CatBoost's ordered TS is leak-free
    cat_cols = list(cat_cols) + [c for c in full.columns if c.startswith(TE_KEY_PREFIX)]
    for c in cat_cols:
        full[c] = full[c].cat.codes.astype(np.int32)
    extra = []
    for c in NUM_AS_CAT:
        full[f"{c}_cat"] = pd.factorize(full[c])[0].astype(np.int32)
        extra.append(f"{c}_cat")
    cat_cols = list(cat_cols) + extra
    return full.iloc[:n].reset_index(drop=True), full.iloc[n:].reset_index(drop=True), cat_cols


def main():
    p = base_parser("catboost")
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--early-stop", type=int, default=200)
    p.add_argument("--ctr-complexity", type=int, default=1,
                   help="max categorical combination order; >1 is very slow on CPU at this scale")
    p.add_argument("--num-as-cat", default=",".join(NUM_AS_CAT),
                   help="numeric columns that also get a categorical copy ('' for none)")
    args = p.parse_args()
    NUM_AS_CAT[:] = [c for c in args.num_as_cat.split(",") if c]

    def fit_predict(fd: FoldData):
        cats = [c for c in fd.cat_cols if c in fd.X_tr.columns]
        model = CatBoostClassifier(
            loss_function="Logloss", eval_metric="AUC",
            iterations=200 if fd.smoke else args.iters, learning_rate=args.lr, depth=args.depth,
            l2_leaf_reg=5.0, random_strength=1.0, bootstrap_type="Bernoulli", subsample=0.8,
            border_count=254, one_hot_max_size=4, max_ctr_complexity=args.ctr_complexity,
            thread_count=C.N_JOBS, random_seed=fd.seed,
            early_stopping_rounds=args.early_stop, use_best_model=True, verbose=0,
            allow_writing_files=False,
        )
        model.fit(Pool(fd.X_tr, fd.y_tr, cat_features=cats), eval_set=Pool(fd.X_va, fd.y_va, cat_features=cats))
        p_va = model.predict_proba(Pool(fd.X_va, cat_features=cats))[:, 1]
        p_te = model.predict_proba(Pool(fd.X_te, cat_features=cats))[:, 1]
        return p_va, p_te, f"best_iter={model.get_best_iteration()}"

    run_cv(args, fit_predict, f"{args.name} (lr={args.lr},d={args.depth})", use_te=False, prepare=prepare)


if __name__ == "__main__":
    main()
