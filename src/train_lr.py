"""Model 5: additive logistic regression on one-hot of every raw value.

Every value of every column (numerics included) becomes its own category, so the model
is a fully additive, non-parametric GAM with no interactions. It scores close to the
GBDTs but errs differently, which helps the blend. Binning monthly_income or adding
pairwise interactions both scored lower on fold 0.

    python src/train_lr.py --n-splits 5
"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from runner import FoldData, base_parser, run_cv


def main():
    p = base_parser("lr", default_groups="")
    p.add_argument("--C", type=float, default=0.05)
    p.add_argument("--min-freq", type=int, default=100, help="values rarer than this are merged")
    args = p.parse_args()

    def fit_predict(fd: FoldData):
        S = lambda X: X.astype(str)
        enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=args.min_freq)
        A = enc.fit_transform(S(fd.X_tr))  # fit on the training fold only
        m = LogisticRegression(C=args.C, max_iter=4000).fit(A, fd.y_tr)
        return (m.predict_proba(enc.transform(S(fd.X_va)))[:, 1],
                m.predict_proba(enc.transform(S(fd.X_te)))[:, 1], f"cols={A.shape[1]}")

    run_cv(args, fit_predict, f"{args.name} (C={args.C},min_freq={args.min_freq})", use_te=False)


if __name__ == "__main__":
    main()
