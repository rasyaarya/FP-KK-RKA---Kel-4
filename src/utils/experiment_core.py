"""
Shared experiment pipeline for Kelompok 4 — Final Project Kecerdasan Komputasional.
Strictly follows EXPERIMENT_RULES.md and main.typ:
- Dataset: cell2cell.csv (51,047 rows, 56 predictor features, target 'Churn')
- Nested Stratified CV: SEEDS = [42, 123, 456], 3 outer folds, 3 inner folds (seed * 10 + fold_idx)
- Preprocessing (fit ONLY on fold train):
  - 6 CAT_COLS -> OneHotEncoder(handle_unknown='ignore', sparse_output=True)
  - 50 NUM_COLS -> StandardScaler() for KNN; unscaled for RF
  - 1 bit in 56-bit mask maps to all OHE indicator columns of its original feature
  - No resampling, no class_weight balancing
- Classifiers (scikit-learn CPU):
  - KNN: KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='uniform', n_jobs=-1)
  - RF:  RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
- Fitness (minimize): 0.99 * (1 - mean_inner_f1_churn) + 0.01 * (mask.sum() / 56)
- Strict evaluation budget: 100 fitness evaluations per (seed, outer_fold, classifier)
- Aggregation: mean of 3 outer folds per seed -> mean and std(ddof=1) across 3 seeds
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEEDS = [42, 123, 456]
N_OUTER_FOLDS = 3
N_INNER_FOLDS = 3
MAX_EVALS = 100
TARGET_COL = "Churn"
CAT_COLS = [
    "ServiceArea",
    "HandsetPrice",
    "CreditRating",
    "PrizmCode",
    "Occupation",
    "MaritalStatus",
]


def load_cell2cell(csv_path: str) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    df = pd.read_csv(csv_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in {csv_path}")
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    if len(feature_cols) != 56:
        raise ValueError(f"Expected 56 predictor features, got {len(feature_cols)}")
    y = df[TARGET_COL].to_numpy(dtype=np.int32)
    X_df = df[feature_cols]
    return X_df, y, feature_cols


@dataclass
class PreparedSplit:
    """Holds preprocessed train/eval matrices with exact original-feature -> column-index mapping."""
    X_train_csc: sparse.csc_matrix
    X_eval_csc: sparse.csc_matrix
    y_train: np.ndarray
    y_eval: np.ndarray
    feat_to_cols: List[np.ndarray]


def prepare_split(
    X_df: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    feature_cols: List[str],
    classifier_name: str,
) -> PreparedSplit:
    """Fit StandardScaler (KNN only) and OneHotEncoder strictly on train_idx, transform train & eval."""
    cat_set = set(CAT_COLS)
    num_cols = [c for c in feature_cols if c not in cat_set]

    X_tr_df = X_df.iloc[train_idx]
    X_ev_df = X_df.iloc[eval_idx]

    # Numeric block
    X_tr_num = X_tr_df[num_cols].to_numpy(dtype=np.float32)
    X_ev_num = X_ev_df[num_cols].to_numpy(dtype=np.float32)
    if classifier_name == "KNN":
        scaler = StandardScaler()
        X_tr_num = scaler.fit_transform(X_tr_num).astype(np.float32, copy=False)
        X_ev_num = scaler.transform(X_ev_num).astype(np.float32, copy=False)

    # Categorical block (OneHotEncoder fit ONLY on train_idx)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    X_tr_cat = ohe.fit_transform(X_tr_df[CAT_COLS])
    X_ev_cat = ohe.transform(X_ev_df[CAT_COLS])

    # Concatenate into CSC for fast column slicing by original feature mask
    X_tr_all = sparse.hstack([sparse.csc_matrix(X_tr_num), X_tr_cat.tocsc()], format="csc")
    X_ev_all = sparse.hstack([sparse.csc_matrix(X_ev_num), X_ev_cat.tocsc()], format="csc")

    # Map each of the 56 original feature indices -> array of column indices in X_*_all
    num_col_pos = {c: idx for idx, c in enumerate(num_cols)}
    cat_col_slices: Dict[str, np.ndarray] = {}
    offset = len(num_cols)
    for col_name, cats in zip(CAT_COLS, ohe.categories_):
        n_cats = len(cats)
        cat_col_slices[col_name] = np.arange(offset, offset + n_cats, dtype=np.int32)
        offset += n_cats

    feat_to_cols: List[np.ndarray] = []
    for col_name in feature_cols:
        if col_name in num_col_pos:
            feat_to_cols.append(np.array([num_col_pos[col_name]], dtype=np.int32))
        else:
            feat_to_cols.append(cat_col_slices[col_name])

    return PreparedSplit(
        X_train_csc=X_tr_all,
        X_eval_csc=X_ev_all,
        y_train=y[train_idx],
        y_eval=y[eval_idx],
        feat_to_cols=feat_to_cols,
    )


def slice_by_mask(split: PreparedSplit, mask: np.ndarray, classifier_name: str):
    active_feats = np.flatnonzero(mask)
    cols = np.concatenate([split.feat_to_cols[i] for i in active_feats])
    X_tr = split.X_train_csc[:, cols].toarray()
    X_ev = split.X_eval_csc[:, cols].toarray()
    return X_tr, X_ev


def build_classifier(classifier_name: str, seed: int):
    if classifier_name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            weights="uniform",
            algorithm="brute",
            n_jobs=-1,
        )
    if classifier_name == "RF":
        return RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown classifier: {classifier_name}")


def repair_zero_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask = (np.asarray(mask) > 0).astype(np.int8)
    if mask.sum() == 0:
        mask = mask.copy()
        mask[int(rng.integers(0, len(mask)))] = 1
    return mask


class BudgetedFitnessEvaluator:
    """
    Evaluates 56-bit feature masks across 3 inner stratified folds.
    Strictly enforces MAX_EVALS = 100: repeated masks still increment eval_count,
    while memoization avoids redundant CPU retraining of identical masks.
    """

    def __init__(
        self,
        inner_splits: List[PreparedSplit],
        classifier_name: str,
        seed: int,
        rng: np.random.Generator,
        max_evals: int = MAX_EVALS,
    ):
        self.inner_splits = inner_splits
        self.classifier_name = classifier_name
        self.seed = seed
        self.rng = rng
        self.max_evals = max_evals
        self.eval_count = 0
        self.cache_hits = 0
        self._cache: Dict[bytes, float] = {}
        self.best_mask: np.ndarray | None = None
        self.best_fitness: float = float("inf")

    def evaluate(self, mask: np.ndarray) -> float:
        if self.eval_count >= self.max_evals:
            raise RuntimeError(f"Evaluation budget exceeded ({self.max_evals})")

        clean_mask = repair_zero_mask(mask, self.rng)
        self.eval_count += 1
        key = clean_mask.tobytes()

        if key in self._cache:
            self.cache_hits += 1
            fit_val = self._cache[key]
        else:
            f1_scores = []
            for sp in self.inner_splits:
                X_tr, X_val = slice_by_mask(sp, clean_mask, self.classifier_name)
                clf = build_classifier(self.classifier_name, self.seed)
                clf.fit(X_tr, sp.y_train)
                y_pred = clf.predict(X_val)
                f1_scores.append(
                    f1_score(sp.y_eval, y_pred, pos_label=1, zero_division=0)
                )
            mean_f1 = float(np.mean(f1_scores))
            n_selected = int(clean_mask.sum())
            fit_val = 0.99 * (1.0 - mean_f1) + 0.01 * (n_selected / 56.0)
            self._cache[key] = fit_val

        if fit_val < self.best_fitness:
            self.best_fitness = fit_val
            self.best_mask = clean_mask.copy()

        return fit_val


def run_nested_cv_experiment(
    method_name: str,
    optimizer_fn: Callable[[BudgetedFitnessEvaluator, np.random.Generator], Tuple[np.ndarray, float]],
    csv_path: str,
    out_dir: str,
    classifiers: List[str] = ("KNN", "RF"),
    seeds: List[int] = tuple(SEEDS),
) -> Tuple[pd.DataFrame, Dict]:
    """
    Runs full nested stratified CV (3 seeds x 3 outer folds) for the given optimizer_fn,
    checkpointing after every outer fold to results_<method>_folds.csv.
    """
    X_df, y, feature_cols = load_cell2cell(csv_path)
    folds_csv = os.path.join(out_dir, f"results_{method_name}_folds.csv")
    summary_json = os.path.join(out_dir, f"results_{method_name}_summary.json")

    if os.path.exists(folds_csv):
        done_df = pd.read_csv(folds_csv)
        records = done_df.to_dict(orient="records")
        completed_keys = {
            (r["classifier"], int(r["seed"]), int(r["outer_fold"])) for r in records
        }
        print(f"[Resume] Loaded {len(records)} completed fold(s) from {folds_csv}")
    else:
        records = []
        completed_keys = set()

    for clf_name in classifiers:
        for seed in seeds:
            outer_cv = StratifiedKFold(
                n_splits=N_OUTER_FOLDS, shuffle=True, random_state=seed
            )
            for fold_idx, (outer_tr_idx, outer_te_idx) in enumerate(
                outer_cv.split(X_df, y)
            ):
                if (clf_name, seed, fold_idx) in completed_keys:
                    print(f"[Skip] {method_name} | {clf_name} | seed={seed} | fold={fold_idx}")
                    continue

                print(
                    f"[Start] {method_name} | {clf_name} | seed={seed} | fold={fold_idx}",
                    flush=True,
                )

                # Prepare inner splits strictly inside outer_tr_idx
                inner_cv = StratifiedKFold(
                    n_splits=N_INNER_FOLDS,
                    shuffle=True,
                    random_state=seed * 10 + fold_idx,
                )
                X_outer_tr_df = X_df.iloc[outer_tr_idx]
                y_outer_tr = y[outer_tr_idx]

                inner_splits = []
                for in_tr_rel, in_val_rel in inner_cv.split(X_outer_tr_df, y_outer_tr):
                    in_tr_abs = outer_tr_idx[in_tr_rel]
                    in_val_abs = outer_tr_idx[in_val_rel]
                    inner_splits.append(
                        prepare_split(X_df, y, in_tr_abs, in_val_abs, feature_cols, clf_name)
                    )

                # Prepare outer split (fit ONLY on outer_tr_idx)
                outer_split = prepare_split(
                    X_df, y, outer_tr_idx, outer_te_idx, feature_cols, clf_name
                )

                rng = np.random.default_rng(seed * 100 + fold_idx)
                evaluator = BudgetedFitnessEvaluator(
                    inner_splits=inner_splits,
                    classifier_name=clf_name,
                    seed=seed,
                    rng=rng,
                    max_evals=MAX_EVALS,
                )

                # Measure time from start of search to end of retrain (per EXPERIMENT_RULES.md)
                t0 = time.perf_counter()
                best_mask, best_fitness = optimizer_fn(evaluator, rng)
                best_mask = repair_zero_mask(best_mask, rng)

                # Retrain classifier on ALL outer training data using selected features
                X_tr_final, X_te_final = slice_by_mask(outer_split, best_mask, clf_name)
                final_clf = build_classifier(clf_name, seed)
                final_clf.fit(X_tr_final, outer_split.y_train)
                elapsed_sec = time.perf_counter() - t0

                # Predict on outer test fold
                y_pred = final_clf.predict(X_te_final)
                y_proba = final_clf.predict_proba(X_te_final)[:, 1]

                rec = {
                    "method": method_name,
                    "classifier": clf_name,
                    "seed": int(seed),
                    "outer_fold": int(fold_idx),
                    "f1": float(f1_score(outer_split.y_eval, y_pred, pos_label=1, zero_division=0)),
                    "precision": float(precision_score(outer_split.y_eval, y_pred, pos_label=1, zero_division=0)),
                    "recall": float(recall_score(outer_split.y_eval, y_pred, pos_label=1, zero_division=0)),
                    "roc_auc": float(roc_auc_score(outer_split.y_eval, y_proba)),
                    "n_features": int(best_mask.sum()),
                    "seconds": float(elapsed_sec),
                    "best_fitness": float(best_fitness),
                    "eval_count": int(evaluator.eval_count),
                    "cache_hits": int(evaluator.cache_hits),
                    "selected_mask": "".join(str(int(b)) for b in best_mask),
                }
                records.append(rec)
                pd.DataFrame(records).to_csv(folds_csv, index=False)

                print(
                    f"[Done]  {method_name} | {clf_name} | seed={seed} | fold={fold_idx} "
                    f"| F1={rec['f1']:.4f} | AUC={rec['roc_auc']:.4f} "
                    f"| Feat={rec['n_features']}/56 | Time={rec['seconds']:.1f}s "
                    f"| Evals={rec['eval_count']} (cache={rec['cache_hits']})",
                    flush=True,
                )

    folds_df = pd.DataFrame(records)
    summary = compute_seed_summary(folds_df, method_name)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return folds_df, summary


def compute_seed_summary(folds_df: pd.DataFrame, method_name: str) -> Dict:
    """Aggregate: mean of 3 outer folds per seed -> mean & std(ddof=1) across 3 seeds."""
    metrics = ["f1", "precision", "recall", "roc_auc", "n_features", "seconds"]
    out = {
        "method": method_name,
        "platform": {
            "processor": platform.processor(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "classifiers": {},
    }
    for clf_name, grp in folds_df.groupby("classifier"):
        per_seed = grp.groupby("seed")[metrics].mean()
        clf_summary = {"n_seeds": int(len(per_seed)), "per_seed_means": per_seed.to_dict(orient="index")}
        for m in metrics:
            vals = per_seed[m].to_numpy(dtype=np.float64)
            clf_summary[m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        out["classifiers"][clf_name] = clf_summary
    return out
