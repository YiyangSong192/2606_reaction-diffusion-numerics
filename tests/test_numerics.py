import unittest

import numpy as np

from src.config import PARAMS
from src.model import compute_laplacian, initial_condition
from src.solvers import simulate


class ModelTests(unittest.TestCase):
    def test_constant_field_has_zero_laplacian(self):
        field = np.full((8, 8), 3.0)
        np.testing.assert_allclose(compute_laplacian(field), 0.0)

    def test_laplacian_wraps_periodic_boundaries(self):
        field = np.zeros((5, 5))
        field[0, 0] = 1.0
        laplacian = compute_laplacian(field)

        self.assertEqual(laplacian[0, 0], -4.0)
        self.assertEqual(laplacian[0, 1], 1.0)
        self.assertEqual(laplacian[1, 0], 1.0)
        self.assertEqual(laplacian[0, -1], 1.0)
        self.assertEqual(laplacian[-1, 0], 1.0)

    def test_initial_condition_is_reproducible(self):
        u1, v1 = initial_condition(n=16, seed=7)
        u2, v2 = initial_condition(n=16, seed=7)
        np.testing.assert_array_equal(u1, u2)
        np.testing.assert_array_equal(v1, v2)


class SolverTests(unittest.TestCase):
    def test_all_methods_finish_a_small_stable_run(self):
        for method in ("euler", "rk4", "imex"):
            with self.subTest(method=method):
                u, v, _snapshots, diagnostics = simulate(
                    PARAMS,
                    n=16,
                    total_time=2.0,
                    dt=0.5,
                    method=method,
                    seed=1,
                )
                self.assertFalse(diagnostics["unstable"])
                self.assertEqual(diagnostics["actual_final_time"], 2.0)
                self.assertTrue(np.all(np.isfinite(u)))
                self.assertTrue(np.all(np.isfinite(v)))

    def test_actual_final_time_records_rounded_step_count(self):
        _u, _v, _snapshots, diagnostics = simulate(
            PARAMS,
            n=16,
            total_time=5.0,
            dt=2.0,
            method="rk4",
            seed=1,
        )
        self.assertEqual(diagnostics["steps_requested"], 2)
        self.assertEqual(diagnostics["actual_final_time"], 4.0)


if __name__ == "__main__":
    unittest.main()
