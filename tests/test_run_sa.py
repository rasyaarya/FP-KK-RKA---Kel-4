import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "utils"), str(SRC / "runners")]

from experiment_core import MAX_EVALS  # noqa: E402
from run_sa import sa_optimize  # noqa: E402


class RecordingEvaluator:
    max_evals = MAX_EVALS

    def __init__(self, scores):
        self.scores = scores
        self.visits = []

    def evaluate(self, mask):
        active = tuple(np.flatnonzero(mask))
        self.visits.append(active)
        return self.scores[active]


class SimulatedAnnealingTest(unittest.TestCase):
    def test_cooling_and_best_mask_with_repeated_evaluations(self):
        initial = np.zeros(56, dtype=np.int8)
        initial[:2] = 1
        rng = Mock(spec=np.random.Generator)
        rng.integers.side_effect = [initial, 0, 2, 3, *([1] * 93), 3, 3, 1]
        rng.random.return_value = 0.75
        evaluator = RecordingEvaluator({
            (0, 1): 0.300,
            (1,): 0.301,
            (1, 2): 0.200,
            (1, 2, 3): 0.201,
            (2, 3): 0.300,
            (2,): 0.300,
        })

        best_mask, best_fitness = sa_optimize(evaluator, rng)

        self.assertEqual(len(evaluator.visits), 100)
        self.assertEqual(evaluator.visits[:5], [(0, 1), (1,), (1, 2), (1, 2, 3), (2, 3)])
        self.assertEqual(evaluator.visits[-3:], [(1, 2), (1, 2, 3), (2,)])
        self.assertEqual(tuple(np.flatnonzero(best_mask)), (1, 2))
        self.assertEqual(best_fitness, 0.200)

    def test_repairs_empty_initial_and_neighbor_before_scoring(self):
        rng = Mock(spec=np.random.Generator)
        rng.integers.side_effect = [np.zeros(56, dtype=np.int8), 0, 0, 4, *([1] * 97), 2]
        rng.random.return_value = 0.0
        evaluator = RecordingEvaluator({
            (0,): 0.300, (4,): 0.200, (1, 4): 0.200, (1, 2, 4): 0.201,
        })

        best_mask, best_fitness = sa_optimize(evaluator, rng)

        self.assertEqual(evaluator.visits[:3], [(0,), (4,), (1, 4)])
        self.assertEqual(tuple(np.flatnonzero(best_mask)), (4,))
        self.assertEqual(evaluator.visits[-1], (1, 2, 4))
        self.assertEqual(best_fitness, 0.200)


if __name__ == "__main__":
    unittest.main()
