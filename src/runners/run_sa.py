"""Simulated Annealing feature selection on Cell2Cell (protokol eksperimen kelompok)."""

from __future__ import annotations

import argparse
import sys
from math import exp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from experiment_core import BudgetedFitnessEvaluator, repair_zero_mask, run_nested_cv_experiment  # noqa: E402
from paths import DATA_CSV, RESULTS_MAIN  # noqa: E402

INITIAL_TEMPERATURE = 0.005
COOLING_RATE = 0.97


def sa_optimize(
    evaluator: BudgetedFitnessEvaluator, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    current = rng.integers(0, 2, size=56, dtype=np.int8)
    if not current.any():
        current = repair_zero_mask(current, rng)
    current_fitness = evaluator.evaluate(current)
    best_mask, best_fitness = current, current_fitness
    temperature = INITIAL_TEMPERATURE

    for _ in range(evaluator.max_evals - 1):
        candidate = current.copy()
        candidate[rng.integers(0, candidate.size)] ^= 1
        if not candidate.any():
            candidate = repair_zero_mask(candidate, rng)
        fitness = evaluator.evaluate(candidate)
        delta = fitness - current_fitness
        if delta <= 0 or rng.random() < exp(-delta / temperature):
            current, current_fitness = candidate, fitness
            if fitness < best_fitness:
                best_mask, best_fitness = candidate, fitness
        temperature *= COOLING_RATE

    return best_mask, best_fitness


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SA feature selection on Cell2Cell.")
    parser.add_argument("--csv", type=Path, default=DATA_CSV)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_MAIN)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    _, summary = run_nested_cv_experiment(
        method_name="sa",
        optimizer_fn=sa_optimize,
        csv_path=str(args.csv),
        out_dir=str(args.out_dir),
    )
    print("\n=== SA (Mean ± SD across 3 seeds) ===")
    for classifier, stats in summary["classifiers"].items():
        print(
            f"{classifier:3s} | F1: {stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} "
            f"| Prec: {stats['precision']['mean']:.4f} "
            f"| Rec: {stats['recall']['mean']:.4f} "
            f"| AUC: {stats['roc_auc']['mean']:.4f} "
            f"| Fitur: {stats['n_features']['mean']:.2f} "
            f"| Detik: {stats['seconds']['mean']:.1f}s"
        )


if __name__ == "__main__":
    main()
