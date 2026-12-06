"""Deterministic, shared Stratified K-Fold assignment persisted to disk.

Every model loads the SAME fold vector so OOF predictions are directly comparable
and safely stackable.

Usage:
    python src/folds.py            # builds 5- and 10-fold files
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

import config as C


def _fold_path(n_splits: int, seed: int):
    return C.FOLDS_DIR / f"folds_k{n_splits}_s{seed}.npy"


def make_folds(y: np.ndarray, n_splits: int, seed: int = C.SEED) -> np.ndarray:
    folds = np.full(len(y), -1, dtype=np.int8)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds[va_idx] = k
    assert (folds >= 0).all()
    return folds


def get_folds(y: np.ndarray, n_splits: int = C.N_SPLITS, seed: int = C.SEED) -> np.ndarray:
    """Load the fold vector from disk (create it on first call) and validate it against y."""
    path = _fold_path(n_splits, seed)
    if path.exists():
        folds = np.load(path)
    else:
        folds = make_folds(y, n_splits, seed)
        np.save(path, folds)
        print(f"[folds] created {path.name}")
    assert len(folds) == len(y), f"fold vector length {len(folds)} != train length {len(y)}"
    assert set(np.unique(folds)) == set(range(n_splits))
    # stratification guard: every fold positive rate within 0.2pp of global rate
    rates = np.array([y[folds == k].mean() for k in range(n_splits)])
    assert np.abs(rates - y.mean()).max() < 2e-3, f"fold positive rates drifted: {rates}"
    return folds


def iter_folds(folds: np.ndarray):
    for k in range(int(folds.max()) + 1):
        yield k, np.flatnonzero(folds != k), np.flatnonzero(folds == k)


if __name__ == "__main__":
    import pandas as pd

    y = pd.read_csv(C.TRAIN_PATH, usecols=[C.TARGET])[C.TARGET].map(C.TARGET_MAP).to_numpy(np.int8)
    for k in (C.N_SPLITS, C.N_SPLITS_FINAL):
        f = get_folds(y, k)
        sizes = np.bincount(f)
        rates = [round(float(y[f == i].mean()), 5) for i in range(k)]
        print(f"k={k}: sizes={sizes.tolist()} pos_rate={rates}")
