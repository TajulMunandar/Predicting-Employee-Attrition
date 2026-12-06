"""Model 1: LightGBM (native categoricals, in-fold TE, multi-seed averaging).

    python src/train_lgbm.py                                     # BEST_GROUPS, 5-fold, seed 42
    python src/train_lgbm.py --groups anomaly --no-save --notes "ablation"
    python src/train_lgbm.py --n-splits 10 --seeds 42,2026,777 --lr 0.02 --name lgbm
    python src/train_lgbm.py --groups all --smoke                # 1 fold, 200 rounds, nothing saved
"""
import lightgbm as lgb

import config as C
from runner import FoldData, base_parser, run_cv


def main():
    p = base_parser("lgbm")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--leaves", type=int, default=63)
    p.add_argument("--min-child", type=int, default=100)
    p.add_argument("--ff", type=float, default=0.7, help="feature_fraction")
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--rounds", type=int, default=20000)
    p.add_argument("--early-stop", type=int, default=200)
    args = p.parse_args()

    def fit_predict(fd: FoldData):
        params = {
            "objective": "binary", "metric": "auc", "learning_rate": args.lr,
            "num_leaves": args.leaves, "max_depth": -1, "min_child_samples": args.min_child,
            "feature_fraction": args.ff, "bagging_fraction": 0.8, "bagging_freq": 1,
            "lambda_l1": 0.0, "lambda_l2": args.l2, "max_bin": 255, "cat_smooth": 10.0,
            "cat_l2": 10.0, "n_jobs": C.N_JOBS, "seed": fd.seed, "verbose": -1,
        }
        dtr = lgb.Dataset(fd.X_tr, fd.y_tr, categorical_feature=fd.cat_cols, free_raw_data=True)
        dva = lgb.Dataset(fd.X_va, fd.y_va, reference=dtr, categorical_feature=fd.cat_cols)
        model = lgb.train(params, dtr, num_boost_round=200 if fd.smoke else args.rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(args.early_stop, verbose=False)])
        it = model.best_iteration
        return model.predict(fd.X_va, num_iteration=it), model.predict(fd.X_te, num_iteration=it), f"best_iter={it}"

    label = f"{args.name} (lr={args.lr},nl={args.leaves},mcs={args.min_child},ff={args.ff},l2={args.l2})"
    run_cv(args, fit_predict, label)


if __name__ == "__main__":
    main()
