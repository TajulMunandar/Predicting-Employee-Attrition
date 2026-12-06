"""Shared helpers: artifact I/O, submission integrity checks, experiment logging."""
from __future__ import annotations

import datetime as dt
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as C


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def fold_aucs(y, oof, folds) -> list[float]:
    return [auc(y[folds == k], oof[folds == k]) for k in range(int(folds.max()) + 1)]


# --------------------------------------------------------------------------- artifacts
def save_artifacts(name: str, oof: np.ndarray, test_pred: np.ndarray) -> None:
    assert oof.shape == (C.EXPECTED_TRAIN_ROWS,), oof.shape
    assert test_pred.shape == (C.EXPECTED_TEST_ROWS,), test_pred.shape
    assert np.isfinite(oof).all() and np.isfinite(test_pred).all()
    np.save(C.OOF_DIR / f"{name}_oof.npy", oof.astype(np.float32))
    np.save(C.OOF_DIR / f"{name}_test.npy", test_pred.astype(np.float32))
    print(f"[artifacts] saved oof/{name}_oof.npy, oof/{name}_test.npy")


def write_submission(test_ids: np.ndarray, preds: np.ndarray, name: str):
    """Validate against sample_submission (shape, id order, NaNs, range) and write CSV."""
    sample = pd.read_csv(C.SAMPLE_SUB_PATH)
    sub = pd.DataFrame({C.ID_COL: test_ids, C.TARGET: preds.astype(np.float64)})

    assert sub.shape == (C.EXPECTED_TEST_ROWS, 2), sub.shape
    assert list(sub.columns) == list(sample.columns), (sub.columns, sample.columns)
    assert (sub[C.ID_COL].to_numpy() == sample[C.ID_COL].to_numpy()).all(), "id misalignment vs sample_submission"
    assert sub[C.ID_COL].min() == C.EXPECTED_TEST_ID_RANGE[0] and sub[C.ID_COL].max() == C.EXPECTED_TEST_ID_RANGE[1]
    assert sub[C.ID_COL].is_unique
    assert sub[C.TARGET].notna().all() and np.isfinite(sub[C.TARGET]).all()
    assert sub[C.TARGET].between(0, 1).all(), "predictions outside [0, 1]"

    path = C.SUB_DIR / f"{name}.csv"
    sub.to_csv(path, index=False)
    print(f"[submission] {path.relative_to(C.ROOT)} shape={sub.shape} mean_pred={sub[C.TARGET].mean():.5f}")
    return path


# --------------------------------------------------------------------------- experiment log
_LOG_HEADER = (
    "# Experiment Log\n\n"
    "Auto-appended by training scripts. Decisions are made on overall OOF ROC-AUC only.\n\n"
    "| time | model | groups | n_feat | folds | seeds | fold AUCs | OOF AUC | min | notes |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)


def log_experiment(model, groups, n_features, n_splits, seeds, fold_scores, oof_auc, minutes, notes=""):
    if not C.EXPERIMENTS_LOG.exists():
        C.EXPERIMENTS_LOG.write_text(_LOG_HEADER, encoding="utf-8")
    row = "| {} | {} | {} | {} | {} | {} | {} | **{:.6f}** | {:.1f} | {} |\n".format(
        dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        model,
        ",".join(groups) if groups else "raw",
        n_features,
        n_splits,
        ",".join(map(str, seeds)),
        " ".join(f"{s:.5f}" for s in fold_scores),
        oof_auc,
        minutes,
        notes.replace("|", "/"),
    )
    with open(C.EXPERIMENTS_LOG, "a", encoding="utf-8") as f:
        f.write(row)
    print(f"[log] appended to {C.EXPERIMENTS_LOG.name}")
