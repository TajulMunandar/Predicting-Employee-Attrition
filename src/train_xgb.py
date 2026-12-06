"""Model 3: XGBoost (hist, native categoricals, strong L1/L2 regularisation).

    python src/train_xgb.py                          # BEST_GROUPS, 5-fold
    python src/train_xgb.py --n-splits 10 --seeds 42,2026,777
"""
import numpy as np
import xgboost as xgb

import config as C
from runner import FoldData, base_parser, run_cv


def make_params(seed: int, lr: float, depth: int = 7) -> dict:
    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "learning_rate": lr,
        "max_depth": depth,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "gamma": 0.0,
        "max_bin": 256,
        "max_cat_to_onehot": 4,
        "nthread": C.N_JOBS,
        "seed": seed,
        "verbosity": 0,
    }


def main():
    p = base_parser("xgb")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--rounds", type=int, default=20000)
    p.add_argument("--early-stop", type=int, default=200)
    args = p.parse_args()

    def fit_predict(fd: FoldData):
        dtr = xgb.DMatrix(fd.X_tr, fd.y_tr, enable_categorical=True)
        dva = xgb.DMatrix(fd.X_va, fd.y_va, enable_categorical=True)
        dte = xgb.DMatrix(fd.X_te, enable_categorical=True)
        bst = xgb.train(
            make_params(fd.seed, args.lr, args.depth), dtr,
            num_boost_round=200 if fd.smoke else args.rounds,
            evals=[(dva, "val")], early_stopping_rounds=args.early_stop, verbose_eval=False,
        )
        rng = (0, bst.best_iteration + 1)
        return (bst.predict(dva, iteration_range=rng), bst.predict(dte, iteration_range=rng),
                f"best_iter={bst.best_iteration}")

    run_cv(args, fit_predict, f"{args.name} (lr={args.lr},d={args.depth})")


if __name__ == "__main__":
    main()
