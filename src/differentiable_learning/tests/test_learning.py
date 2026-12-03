"""Analytic checks. No SWE solver or hydraulic input files are used."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from differentiable_learning.parameters import DEFAULT_SPACE, make_cell_parameter_mapping
from differentiable_learning.objective import make_value_and_gradient
from differentiable_learning.lbfgsb import calibrate, select_best


class LearningTests(unittest.TestCase):
    def test_parameter_order_and_core_mapping(self):
        regions = np.array([1, 2, 3, 1, 4, 5, 6])
        core = np.array([1, 1, 1, 0, 0, 0, 0], dtype=bool)
        baseline = np.arange(7, dtype=float)
        theta = np.array([1., -2., 3., .02, .03, .04, .05, .06, .07])
        mapping = make_cell_parameter_mapping(baseline, regions, core)
        bed, manning = mapping(theta)
        np.testing.assert_allclose(bed, baseline + [1, -2, 3, 0, 0, 0, 0])
        np.testing.assert_allclose(manning, [.02, .03, .04, .02, .05, .06, .07])
        derivative = jax.jacrev(lambda p: mapping(p)[0])(jnp.asarray(theta))
        np.testing.assert_allclose(derivative[:3, :3], np.eye(3))
        np.testing.assert_allclose(derivative[3:], 0)
        np.testing.assert_allclose(DEFAULT_SPACE.to_physical(DEFAULT_SPACE.to_scaled(theta)), theta)

    def test_loss_window_and_gradient(self):
        times = np.arange(241) * 3600.0
        observations = np.full(241, 1.0)
        observations[:72] = 1e6
        observations[100] = np.nan
        def predict(theta, requested_times):
            return theta[0] + theta[3] * requested_times / 864000.0
        value_gradient = make_value_and_gradient(predict, times, observations)
        theta = np.array(DEFAULT_SPACE.initial)
        loss, gradient = value_gradient(theta)
        keep = (times >= 259200) & np.isfinite(observations)
        self.assertEqual(keep.sum(), 168)
        residual = theta[0] + theta[3] * times[keep] / 864000.0 - observations[keep]
        self.assertAlmostEqual(float(loss), np.mean(residual**2), places=12)
        expected = np.zeros(9)
        expected[0] = 2 * residual.mean()
        expected[3] = 2 * np.mean(residual * times[keep] / 864000.0)
        np.testing.assert_allclose(gradient, expected, atol=1e-12)
        with self.assertRaises(ValueError):
            make_value_and_gradient(predict, times, np.full(241, np.nan))

    def test_recovery_and_evaluation_replay(self):
        space = DEFAULT_SPACE
        target = space.to_physical(np.linspace(.15, .85, 9))
        calls = []
        def objective(theta):
            calls.append(theta.copy())
            error = (theta - target) / space.width
            return np.dot(error, error), 2 * error / space.width
        with tempfile.TemporaryDirectory() as directory:
            summary = calibrate(objective, directory, run_identity="analytic-test-v1", maxiter=10)
            np.testing.assert_allclose(summary["best_parameter_values"], target, atol=1e-8)
            self.assertLess(summary["best_loss_m2"], 1e-16)
            evaluations = len(calls)
            replay = calibrate(objective, directory, run_identity="analytic-test-v1", maxiter=10, resume=True)
            self.assertEqual(len(calls), evaluations)
            self.assertEqual(replay, summary)
            journal = json.loads((Path(directory) / "search_checkpoint.json").read_text())
            self.assertEqual(len(journal["history"]), evaluations)
            self.assertEqual(select_best(journal["history"])["evaluation"], summary["best_evaluation"])
            with self.assertRaises(ValueError):
                calibrate(objective, directory, run_identity="different-inputs", resume=True)

    def test_interrupted_search_reuses_completed_evaluation(self):
        calls = []
        target = DEFAULT_SPACE.to_physical(np.full(9, .3))
        def objective(theta):
            calls.append(theta.copy())
            residual = (theta-target)/DEFAULT_SPACE.width
            return float(residual @ residual), 2*residual/DEFAULT_SPACE.width
        def interrupt(theta):
            if len(calls) == 1:
                raise RuntimeError("Simulated interruption")
            return objective(theta)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                calibrate(interrupt, directory, run_identity="interruption-test")
            journal = json.loads((Path(directory) / "search_checkpoint.json").read_text())
            self.assertEqual(len(journal["history"]), 1)
            result = calibrate(objective, directory, run_identity="interruption-test", resume=True)
            np.testing.assert_allclose(result["best_parameter_values"], target, atol=1e-8)
            self.assertEqual(len(calls), result["objective_evaluations"])


if __name__ == "__main__":
    unittest.main()
