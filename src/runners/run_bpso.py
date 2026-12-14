"""
Binary Particle Swarm Optimization (BPSO) feature selection experiment.
Follows Kennedy & Eberhart (1997), main.typ, and protokol eksperimen kelompok:
- 10 particles x 10 iterations = 100 fitness evaluations (exact budget)
- Velocity update with inertia w, cognitive c1, social c2, clamped to [-v_max, v_max]
- Sigmoid transfer function: P(bit_j = 1) = 1 / (1 + exp(-v_j))
- Evaluates both KNN (k=5) and Random Forest (n_estimators=100) across 3 seeds x 3 outer folds
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from paths import DATA_CSV, RESULTS_MAIN  # noqa: E402
from experiment_core import (  # noqa: E402
    BudgetedFitnessEvaluator,
    SEEDS,
    repair_zero_mask,
    run_nested_cv_experiment,
)


def sigmoid(v: np.ndarray) -> np.ndarray:
    v_clipped = np.clip(v, -6.0, 6.0)
    return 1.0 / (1.0 + np.exp(-v_clipped))


def bpso_optimize(
    evaluator: BudgetedFitnessEvaluator,
    rng: np.random.Generator,
    n_particles: int = 10,
    n_features: int = 56,
    w: float = 0.72,
    c1: float = 1.49,
    c2: float = 1.49,
    v_max: float = 4.0,
) -> Tuple[np.ndarray, float]:
    """
    Standard Binary PSO (Kennedy & Eberhart, 1997).
    Runs until evaluator.eval_count reaches evaluator.max_evals (100 = 10 particles x 10 iters).
    """
    # Initialize swarm positions (random binary masks) and velocities
    positions = rng.integers(0, 2, size=(n_particles, n_features), dtype=np.int8)
    for i in range(n_particles):
        positions[i] = repair_zero_mask(positions[i], rng)
    velocities = rng.uniform(-1.0, 1.0, size=(n_particles, n_features))

    pbest_pos = positions.copy()
    pbest_fit = np.full(n_particles, np.inf, dtype=np.float64)
    gbest_pos = positions[0].copy()
    gbest_fit = float("inf")

    # Iteration 0: evaluate initial population
    for i in range(n_particles):
        if evaluator.eval_count >= evaluator.max_evals:
            break
        fit = evaluator.evaluate(positions[i])
        pbest_fit[i] = fit
        pbest_pos[i] = positions[i].copy()
        if fit < gbest_fit:
            gbest_fit = fit
            gbest_pos = positions[i].copy()

    # Subsequent iterations until budget (100 evals) is exhausted
    while evaluator.eval_count < evaluator.max_evals:
        for i in range(n_particles):
            if evaluator.eval_count >= evaluator.max_evals:
                break
            r1 = rng.random(n_features)
            r2 = rng.random(n_features)
            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest_pos[i] - positions[i])
                + c2 * r2 * (gbest_pos - positions[i])
            )
            velocities[i] = np.clip(velocities[i], -v_max, v_max)
            probs = sigmoid(velocities[i])
            new_pos = (rng.random(n_features) < probs).astype(np.int8)
            new_pos = repair_zero_mask(new_pos, rng)
            positions[i] = new_pos

            fit = evaluator.evaluate(new_pos)
            if fit < pbest_fit[i]:
                pbest_fit[i] = fit
                pbest_pos[i] = new_pos.copy()
            if fit < gbest_fit:
                gbest_fit = fit
                gbest_pos = new_pos.copy()

    return gbest_pos, gbest_fit


def main():
    parser = argparse.ArgumentParser(description="Run BPSO feature selection on Cell2Cell.")
    parser.add_argument(
        "--csv",
        default=str(DATA_CSV),
        help="Path to cell2cell.csv",
    )
    parser.add_argument(
        "--out-dir",
        default=str(RESULTS_MAIN),
        help="Directory to save results CSV/JSON",
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=["KNN", "RF"],
        choices=["KNN", "RF"],
        help="Classifiers to run",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
        help="Seeds to run (default: 42 123 456)",
    )
    args = parser.parse_args()

    folds_df, summary = run_nested_cv_experiment(
        method_name="bpso",
        optimizer_fn=bpso_optimize,
        csv_path=args.csv,
        out_dir=args.out_dir,
        classifiers=args.classifiers,
        seeds=args.seeds,
    )

    print("\n=== SUMMARY (Table 3 Format: Mean ± SD across 3 seeds) ===")
    for clf_name, stats in summary["classifiers"].items():
        print(
            f"{clf_name:3s} | F1: {stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} "
            f"| Prec: {stats['precision']['mean']:.4f} "
            f"| Rec: {stats['recall']['mean']:.4f} "
            f"| AUC: {stats['roc_auc']['mean']:.4f} "
            f"| Fitur: {stats['n_features']['mean']:.2f} "
            f"| Detik: {stats['seconds']['mean']:.1f}s"
        )


if __name__ == "__main__":
    main()
