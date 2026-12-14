"""Pembanding tanpa seleksi fitur: KNN dan RF memakai seluruh 56 fitur.

Memakai pipeline bersama yang sama persis (nested CV 3x3, seed, prapemrosesan).
"Optimizer"-nya hanya mengevaluasi satu mask berisi 56 fitur, tanpa pencarian.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from experiment_core import BudgetedFitnessEvaluator, run_nested_cv_experiment  # noqa: E402
from paths import DATA_CSV, RESULTS_MAIN  # noqa: E402


def all_features(
    evaluator: BudgetedFitnessEvaluator, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    mask = np.ones(56, dtype=np.int8)
    return mask, evaluator.evaluate(mask)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 56-feature baseline on Cell2Cell.")
    parser.add_argument("--csv", type=Path, default=DATA_CSV)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_MAIN)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    _, summary = run_nested_cv_experiment(
        method_name="baseline",
        optimizer_fn=all_features,
        csv_path=str(args.csv),
        out_dir=str(args.out_dir),
    )
    print("\n=== Semua 56 fitur (Mean ± SD across 3 seeds) ===")
    for classifier, stats in summary["classifiers"].items():
        print(
            f"{classifier:3s} | F1: {stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} "
            f"| Prec: {stats['precision']['mean']:.4f} "
            f"| Rec: {stats['recall']['mean']:.4f} "
            f"| AUC: {stats['roc_auc']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
