"""Shared CV driver used by every train_*.py script.

A model script only supplies `fit_predict(fold_data) -> (p_val, p_test, info)`; the
runner handles data/feature loading, the shared fold split, in-fold target encoding,
multi-seed averaging, metrics, artifacts, submission and experiment logging.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

import config as C
from features import FEATURE_GROUPS, TE_KEY_PREFIX, build_features, load_data, target_encode_in_fold
from folds import get_folds, iter_folds
from utils import Timer, auc, fold_aucs, log_experiment, save_artifacts, write_submission


@dataclass
class FoldData:
    X_tr: pd.DataFrame
    y_tr: np.ndarray
    X_va: pd.DataFrame
    y_va: np.ndarray
    X_te: pd.DataFrame
    cat_cols: list
    seed: int
    fold: int
    smoke: bool = False
    extra: dict = field(default_factory=dict)


def base_parser(default_name: str, default_groups: str = ",".join(C.BEST_GROUPS)) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default=default_groups, help="comma-separated groups, 'all', or '' for raw")
    p.add_argument("--n-splits", type=int, default=C.N_SPLITS)
    p.add_argument("--seeds", default="42")
    p.add_argument("--name", default=default_name)
    p.add_argument("--notes", default="")
    p.add_argument("--no-sub", action="store_true")
    p.add_argument("--no-save", action="store_true", help="log only (ablations)")
    p.add_argument("--smoke", action="store_true", help="first fold only, reduced budget, save nothing")
    return p


def parse_groups(s: str) -> list[str]:
    return list(FEATURE_GROUPS) if s == "all" else [g for g in s.split(",") if g]


def add_target_encodings(X_tr, X_va, X_te, y_tr, te_cols, seed):
    """Fit TE on the training fold only; add te_<col>; drop encode-only (tekey_) keys."""
    if not te_cols:
        return X_tr, X_va, X_te
    enc = {"tr": {}, "va": {}, "te": {}}
    for col in te_cols:
        tr_enc, (va_enc, te_enc) = target_encode_in_fold(X_tr[col], y_tr, [X_va[col], X_te[col]], seed=seed)
        name = "te_" + col.removeprefix(TE_KEY_PREFIX)
        enc["tr"][name], enc["va"][name], enc["te"][name] = tr_enc, va_enc, te_enc
    keys = [c for c in te_cols if c.startswith(TE_KEY_PREFIX)]
    out = []
    for X, part in ((X_tr, "tr"), (X_va, "va"), (X_te, "te")):
        add = pd.DataFrame(enc[part], index=X.index)
        out.append(pd.concat([X.drop(columns=keys), add], axis=1))
    return tuple(out)


def run_cv(args, fit_predict: Callable[[FoldData], tuple], model_label: str,
           use_te: bool = True, prepare: Callable | None = None):
    """prepare(X, X_test, cat_cols) -> (X, X_test, cat_cols) for model-specific global
    transforms that are target-free (e.g. casting columns); stateful scalers belong in
    fit_predict so they are fit per fold."""
    groups = parse_groups(args.groups)
    seeds = [int(s) for s in args.seeds.split(",")]

    with Timer() as t_all:
        train, test, y, test_ids = load_data()
        X, X_test, cat_cols, te_cols = build_features(train, test, groups)
        del train, test
        if not use_te:
            te_cols = []
        if prepare is not None:
            X, X_test, cat_cols = prepare(X, X_test, cat_cols)
        folds = get_folds(y, args.n_splits)
        n_feat = X.shape[1] + len(te_cols) - sum(c.startswith(TE_KEY_PREFIX) for c in te_cols)
        print(f"[data] X={X.shape} groups={groups or 'raw'} cat={cat_cols} te={te_cols}")

        oof = np.zeros(len(X))
        test_pred = np.zeros(len(X_test))
        for seed in seeds:
            oof_s = np.zeros(len(X))
            test_s = np.zeros(len(X_test))
            for k, tr_idx, va_idx in iter_folds(folds):
                X_tr, X_va, X_te = add_target_encodings(X.iloc[tr_idx], X.iloc[va_idx], X_test,
                                                        y[tr_idx], te_cols, seed)
                fd = FoldData(X_tr, y[tr_idx], X_va, y[va_idx], X_te, cat_cols, seed, k, args.smoke)
                with Timer() as t:
                    p_va, p_te, info = fit_predict(fd)
                oof_s[va_idx] = p_va
                test_s += p_te / args.n_splits
                print(f"  seed={seed} fold={k} auc={auc(y[va_idx], p_va):.6f} {info} [{t.elapsed:.0f}s]", flush=True)
                if args.smoke:
                    print("[smoke] ok — first fold only, nothing saved")
                    return None
            print(f"[seed {seed}] OOF AUC={auc(y, oof_s):.6f}")
            oof += oof_s / len(seeds)
            test_pred += test_s / len(seeds)

    per_fold = fold_aucs(y, oof, folds)
    oof_auc = auc(y, oof)
    print("per-fold AUC:", " ".join(f"{s:.6f}" for s in per_fold))
    print(f"OVERALL OOF AUC = {oof_auc:.6f}  (fold std {np.std(per_fold):.6f})  [{t_all.elapsed / 60:.1f} min]")
    log_experiment(model_label, groups, n_feat, args.n_splits, seeds, per_fold, oof_auc,
                   t_all.elapsed / 60, args.notes)
    if not args.no_save:
        save_artifacts(args.name, oof, test_pred)
        if not args.no_sub:
            write_submission(test_ids, test_pred, args.name)
    return oof_auc
