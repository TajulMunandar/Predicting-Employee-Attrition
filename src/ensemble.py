"""Blend model artifacts from oof/ and export the final submission.

Candidates (each on raw probabilities and on percentile ranks where meaningful):
  * equal-weight mean
  * Nelder-Mead weights maximising OOF ROC-AUC
  * Caruana hill climbing (greedy forward selection with replacement)
  * logistic-regression stacking on logit(p)

Every fitted method is scored honestly with outer CV over the shared fold split
(fit on K-1 folds of OOF predictions, score the held-out fold). The method with the
best honest score is refit on the full OOF matrix and applied to the test arrays.

    python src/ensemble.py --models lgbm,catboost,xgb,mlp --n-splits 10
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

import config as C
from features import load_data
from folds import get_folds, iter_folds
from utils import auc, write_submission


# --------------------------------------------------------------------------- loading
def discover_models() -> list[str]:
    names = sorted(p.name[:-len("_oof.npy")] for p in C.OOF_DIR.glob("*_oof.npy"))
    return [n for n in names if (C.OOF_DIR / f"{n}_test.npy").exists()]


def load_matrix(names):
    oof = np.column_stack([np.load(C.OOF_DIR / f"{n}_oof.npy").astype(np.float64) for n in names])
    test = np.column_stack([np.load(C.OOF_DIR / f"{n}_test.npy").astype(np.float64) for n in names])
    assert oof.shape == (C.EXPECTED_TRAIN_ROWS, len(names)), oof.shape
    assert test.shape == (C.EXPECTED_TEST_ROWS, len(names)), test.shape
    assert np.isfinite(oof).all() and np.isfinite(test).all()
    return oof, test


def to_rank(M):
    return np.column_stack([rankdata(M[:, j]) / len(M) for j in range(M.shape[1])])


# --------------------------------------------------------------------------- blenders
# each blender: fit(P, y) -> params ; apply(P, params) -> scores
def _norm(w):
    w = np.abs(w)
    return w / w.sum() if w.sum() > 0 else np.full_like(w, 1 / len(w))


class Mean:
    def fit(self, P, y):
        return None

    def apply(self, P, params):
        return P.mean(1)


class NelderMead:
    def fit(self, P, y):
        m = P.shape[1]
        res = minimize(lambda w: -auc(y, P @ _norm(w)), np.full(m, 1 / m), method="Nelder-Mead",
                       options={"maxiter": 60 * m, "xatol": 1e-4, "fatol": 1e-7})
        return _norm(res.x)

    def apply(self, P, w):
        return P @ w


class HillClimb:
    def __init__(self, max_steps=40):
        self.max_steps = max_steps

    def fit(self, P, y):
        m = P.shape[1]
        counts = np.zeros(m)
        counts[int(np.argmax([auc(y, P[:, j]) for j in range(m)]))] = 1
        best = auc(y, P @ (counts / counts.sum()))
        for _ in range(self.max_steps):
            trials = []
            for j in range(m):
                c = counts.copy()
                c[j] += 1
                trials.append(auc(y, P @ (c / c.sum())))
            j = int(np.argmax(trials))
            if trials[j] <= best + 1e-7:
                break
            counts[j] += 1
            best = trials[j]
        return counts / counts.sum()

    def apply(self, P, w):
        return P @ w


class LogitStack:
    def fit(self, P, y):
        Z = logit(np.clip(P, 1e-6, 1 - 1e-6))
        return LogisticRegression(C=1.0, max_iter=1000).fit(Z, y)

    def apply(self, P, model):
        return model.predict_proba(logit(np.clip(P, 1e-6, 1 - 1e-6)))[:, 1]


def honest_cv(blender, P, y, folds):
    """Outer CV over the shared folds: no blend is scored on rows it was fit on."""
    out = np.zeros(len(y))
    for _, tr, va in iter_folds(folds):
        out[va] = blender.apply(P[va], blender.fit(P[tr], y[tr]))
    # each fold's blend is fit separately (different output scales), so average per-fold AUC
    return float(np.mean([auc(y[folds == k], out[folds == k]) for k in range(int(folds.max()) + 1)]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma-separated artifact names (default: all in oof/)")
    ap.add_argument("--exclude", default="", help="comma-separated names to drop")
    ap.add_argument("--n-splits", type=int, default=C.N_SPLITS_FINAL, help="fold split used for honest CV")
    ap.add_argument("--name", default="ensemble")
    args = ap.parse_args()

    names = [n for n in args.models.split(",") if n] or discover_models()
    names = [n for n in names if n not in set(args.exclude.split(","))]
    assert names, "no model artifacts found in oof/"

    _, _, y, test_ids = load_data()
    folds = get_folds(y, args.n_splits)
    oof_raw, test_raw = load_matrix(names)
    oof_rank, test_rank = to_rank(oof_raw), to_rank(test_raw)

    print("individual OOF AUC (mean of per-fold AUC in brackets):")
    for j, n in enumerate(names):
        pf = np.mean([auc(y[folds == k], oof_raw[folds == k, j]) for k in range(args.n_splits)])
        print(f"  {n:<24s} {auc(y, oof_raw[:, j]):.6f}  [{pf:.6f}]")
    print("OOF correlation (Spearman):")
    print(pd.DataFrame(oof_rank, columns=names).corr().round(4).to_string())

    candidates = {
        "raw_mean": (Mean(), "raw"),
        "rank_mean": (Mean(), "rank"),
        "raw_nelder_mead": (NelderMead(), "raw"),
        "rank_nelder_mead": (NelderMead(), "rank"),
        "rank_hill_climb": (HillClimb(), "rank"),
        "logit_stack": (LogitStack(), "raw"),
    }
    if len(names) == 1:
        candidates = {"raw_mean": candidates["raw_mean"]}

    results = {}
    print("\nhonest outer-CV score (mean per-fold AUC):")
    for key, (blender, space) in candidates.items():
        P = oof_rank if space == "rank" else oof_raw
        results[key] = honest_cv(blender, P, y, folds)
        print(f"  {key:<18s} {results[key]:.6f}")

    best_key = max(results, key=results.get)
    blender, space = candidates[best_key]
    P_oof, P_test = (oof_rank, test_rank) if space == "rank" else (oof_raw, test_raw)
    params = blender.fit(P_oof, y)
    if isinstance(params, np.ndarray):
        print(f"\nweights ({best_key}): " + ", ".join(f"{n}={w:.3f}" for n, w in zip(names, params)))
    full_oof_auc = auc(y, blender.apply(P_oof, params))
    final = blender.apply(P_test, params)
    if space == "rank":  # keep submission inside [0, 1]
        final = rankdata(final) / len(final)
    print(f"selected: {best_key}  honest CV={results[best_key]:.6f}  in-sample OOF={full_oof_auc:.6f}")

    write_submission(test_ids, np.clip(final, 0, 1), f"{args.name}_{best_key}")
    with open(C.EXPERIMENTS_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n**Ensemble** `{','.join(names)}` ({args.n_splits}-fold honest CV): "
                + ", ".join(f"{k}={v:.6f}" for k, v in results.items())
                + f" -> selected **{best_key}**\n")


if __name__ == "__main__":
    main()
