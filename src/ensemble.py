"""Blend model artifacts from oof/ and export the final submission.

Candidates (each on raw probabilities and on percentile ranks where meaningful):
  * equal-weight mean
  * Nelder-Mead weights maximising OOF ROC-AUC
  * Caruana hill climbing (greedy forward selection with replacement)
  * logistic-regression stacking on logit(p)

Every fitted method is scored honestly with outer CV over the shared fold split
(fit on K-1 folds of OOF predictions, score the held-out fold). The method with the
best honest score is refit on the full OOF matrix and applied to the test arrays.

    python src/ensemble.py                                   # 2 final slots (10-fold artifacts)
    python src/ensemble.py --mode custom --models a,b --n-splits 5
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


def fast_auc(y, s) -> float:
    """Mann-Whitney AUC from one argsort (~5x faster than roc_auc_score). Ties are broken
    by order, which is negligible for continuous blends; used only inside optimisers."""
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    n_pos = float(pos.sum())  # float: Windows numpy sums bools as int32 (overflow)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos)))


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
        res = minimize(lambda w: -fast_auc(y, P @ _norm(w)), np.full(m, 1 / m), method="Nelder-Mead",
                       options={"maxiter": 25 * m, "xatol": 1e-3, "fatol": 1e-6})
        return _norm(res.x)

    def apply(self, P, w):
        return P @ w


class HillClimb:
    def __init__(self, max_steps=25):
        self.max_steps = max_steps

    def fit(self, P, y):
        m = P.shape[1]
        counts = np.zeros(m)
        counts[int(np.argmax([fast_auc(y, P[:, j]) for j in range(m)]))] = 1
        best = fast_auc(y, P @ (counts / counts.sum()))
        for _ in range(self.max_steps):
            trials = []
            for j in range(m):
                c = counts.copy()
                c[j] += 1
                trials.append(fast_auc(y, P @ (c / c.sum())))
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
CANDIDATES = {
    "raw_mean": (Mean(), "raw"),
    "rank_mean": (Mean(), "rank"),
    "raw_nelder_mead": (NelderMead(), "raw"),
    "rank_nelder_mead": (NelderMead(), "rank"),
    "rank_hill_climb": (HillClimb(), "rank"),
    "logit_stack": (LogitStack(), "raw"),
}
# Final-submission slots (Kaggle lets you pick 2):
#   slot 1  safe GBDT trio, OOF-optimised weights
#   slot 2  full hybrid (GBDT + MLP), rank averaging
SLOT1_METHODS = ["raw_nelder_mead", "rank_nelder_mead", "rank_hill_climb"]
SLOT2_METHODS = ["rank_mean", "rank_nelder_mead", "rank_hill_climb"]


def blend(names, methods, y, folds, test_ids, out_name):
    """Score `methods` by honest outer CV, refit the best on full OOF, write a submission."""
    n_splits = int(folds.max()) + 1
    oof_raw, test_raw = load_matrix(names)
    oof_rank, test_rank = to_rank(oof_raw), to_rank(test_raw)
    per_fold = lambda p: float(np.mean([auc(y[folds == k], p[folds == k]) for k in range(n_splits)]))

    print(f"\n===== {out_name}: {names}")
    singles = {n: per_fold(oof_raw[:, j]) for j, n in enumerate(names)}
    for n in names:
        print(f"  single {n:<20s} OOF {auc(y, oof_raw[:, names.index(n)]):.6f}  [per-fold {singles[n]:.6f}]")
    print("  Spearman correlation of OOF:")
    print(pd.DataFrame(oof_rank, columns=names).corr().round(4).to_string())
    if len(names) == 1:
        methods = ["raw_mean"]

    results = {}
    for key in methods:
        blender, space = CANDIDATES[key]
        results[key] = honest_cv(blender, oof_rank if space == "rank" else oof_raw, y, folds)
        print(f"  honest CV {key:<18s} {results[key]:.6f}")

    best_key = max(results, key=results.get)
    blender, space = CANDIDATES[best_key]
    P_oof, P_test = (oof_rank, test_rank) if space == "rank" else (oof_raw, test_raw)
    params = blender.fit(P_oof, y)
    if isinstance(params, np.ndarray):
        print("  weights: " + ", ".join(f"{n}={w:.3f}" for n, w in zip(names, params)))
    final = blender.apply(P_test, params)
    if space == "rank":  # rank blends -> percentile so the file stays in [0, 1]
        final = rankdata(final) / len(final)
    best_single = max(singles, key=singles.get)
    print(f"  selected {best_key}: honest CV {results[best_key]:.6f} "
          f"(best single {best_single} {singles[best_single]:.6f}, "
          f"gain {results[best_key] - singles[best_single]:+.6f})")

    path = write_submission(test_ids, np.clip(final, 0, 1), f"{out_name}_{best_key}")
    with open(C.EXPERIMENTS_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n**{out_name}** `{','.join(names)}` ({n_splits}-fold honest CV, mean per-fold AUC): "
                + ", ".join(f"{k}={v:.6f}" for k, v in results.items())
                + f" -> **{best_key}** (best single {best_single}={singles[best_single]:.6f}) -> `{path.name}`\n")
    return best_key, results[best_key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["slots", "custom"], default="slots",
                    help="slots: write the two final submissions; custom: blend --models with every method")
    ap.add_argument("--gbdt", default="lgbm,catboost,xgb", help="slot-1 models (and slot-2 GBDT part)")
    ap.add_argument("--nn", default="mlp", help="neural models added in slot 2")
    ap.add_argument("--models", default="", help="custom mode: names (default: all in oof/)")
    ap.add_argument("--exclude", default="", help="custom mode: names to drop")
    ap.add_argument("--n-splits", type=int, default=C.N_SPLITS_FINAL, help="fold split the models were trained on")
    ap.add_argument("--name", default="ensemble")
    args = ap.parse_args()

    _, _, y, test_ids = load_data()
    folds = get_folds(y, args.n_splits)
    split = lambda s: [n for n in s.split(",") if n]

    if args.mode == "slots":
        gbdt, nn = split(args.gbdt), split(args.nn)
        s1 = blend(gbdt, SLOT1_METHODS, y, folds, test_ids, "final1_gbdt_trio")
        s2 = blend(gbdt + nn, SLOT2_METHODS, y, folds, test_ids, "final2_full_hybrid_rank")
        print(f"\nSLOT 1 (safe, GBDT trio)      {s1[0]:<18s} honest CV {s1[1]:.6f}")
        print(f"SLOT 2 (full hybrid, ranked)  {s2[0]:<18s} honest CV {s2[1]:.6f}")
    else:
        names = split(args.models) or discover_models()
        names = [n for n in names if n not in set(split(args.exclude))]
        assert names, "no model artifacts found in oof/"
        blend(names, list(CANDIDATES), y, folds, test_ids, args.name)


if __name__ == "__main__":
    main()
