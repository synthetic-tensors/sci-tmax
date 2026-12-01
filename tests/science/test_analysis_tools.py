"""Numerical contracts for the public, policy-free analysis helpers."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is an optional local dependency and is pinned in the task image")
class AnalysisToolsTests(unittest.TestCase):
    def setUp(self):
        from scitmax import analysis_tools
        self.tools = analysis_tools

    def test_known_linear_interpolation_and_extrapolation_uncertainty(self):
        X = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
        y = 3.0 + 2.0 * X[:, 0]
        model = self.tools.fit_ridge(X, y, alpha=0, noise_variance=0.25)
        means, errors = self.tools.predict(model, [[0.0], [0.5], [4.0]])
        np.testing.assert_allclose(means, [3.0, 4.0, 11.0], rtol=1e-12, atol=1e-12)
        self.assertGreater(errors[2], errors[0])
        self.assertTrue((errors > 0).all())
        self.assertAlmostEqual(model.coefficients[0], 2.0)
        self.assertAlmostEqual(model.intercept, 3.0)

    def test_collinear_features_are_regularized_and_unresolved_directions_have_uncertainty(self):
        X = np.array([[-2.0, -4.0], [-1.0, -2.0], [0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
        with self.assertRaises(ValueError):
            self.tools.fit_ridge(X, X[:, 0], alpha=0)
        model = self.tools.fit_ridge(X, X[:, 0], alpha=0.5, noise_variance=0.25)
        means, errors = self.tools.predict(model, [[1.0, 2.0], [1.0, -2.0]])
        self.assertEqual(model.rank, 1)
        self.assertTrue(np.isfinite(means).all())
        self.assertGreater(errors[1], errors[0])

    def test_more_features_than_samples_has_finite_prior_uncertainty(self):
        model = self.tools.fit_ridge([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [1.0, 2.0], alpha=1.0, noise_variance=1.0)
        _, errors = self.tools.predict(model, [[0.5, 0.5, 0.0], [0.5, 0.5, 2.0]])
        self.assertGreater(errors[1], errors[0])

    def test_mean_is_usable_when_variance_is_unestimable(self):
        model = self.tools.fit_ridge([[0.0], [1.0]], [2.0, 3.0], alpha=0)
        self.assertIsNone(model.residual_variance)
        np.testing.assert_allclose(model.predict([[0.5]]), [2.5])
        with self.assertRaises(ValueError):
            self.tools.predict(model, [[0.5]])

    def test_invalid_shapes_units_are_not_coerced_and_nonfinite_values_rejected(self):
        invalid = [
            ([1.0, 2.0], [1.0, 2.0], 1.0),
            ([[1.0], [2.0]], [1.0], 1.0),
            ([[1.0], [np.nan]], [1.0, 2.0], 1.0),
            ([[1.0], [2.0]], [1.0, np.inf], 1.0),
            ([["1.0"], ["2.0"]], [1.0, 2.0], 1.0),
            ([[True], [False]], [1.0, 2.0], 1.0),
            ([[1.0], [2.0]], [1.0, 2.0], -1.0),
            ([[1.0], [2.0]], [1.0, 2.0], np.nan),
        ]
        for X, y, alpha in invalid:
            with self.subTest(X=X, y=y, alpha=alpha), self.assertRaises(ValueError):
                self.tools.fit_ridge(X, y, alpha)
        model = self.tools.fit_ridge([[0.0], [1.0], [2.0]], [0.0, 1.0, 2.0])
        for X in ([[1.0, 2.0]], [[np.inf]]):
            with self.assertRaises(ValueError):
                self.tools.predict(model, X)

    def test_feature_matrix_uses_explicit_order_and_only_requested_public_features(self):
        candidates = [
            {"id": "a", "features": {"x": 1.0, "z": 4.0}, "private": object(), "target": object()},
            {"id": "b", "features": {"x": 2.0, "z": 5.0}, "private": object(), "target": object()},
        ]
        np.testing.assert_array_equal(self.tools.feature_matrix(candidates, ["z", "x"]), [[4.0, 1.0], [5.0, 2.0]])
        for names in (["missing"], ["x", "x"], []):
            with self.assertRaises(ValueError):
                self.tools.feature_matrix(candidates, names)
        for value in (True, "4.0", np.nan):
            with self.assertRaises(ValueError):
                self.tools.feature_matrix([{"features": {"x": value}}], ["x"])

    def test_hamming_requires_alignment_and_reports_exact_mismatches(self):
        matrix = self.tools.pairwise_hamming(["ACDE", "ACDF", "VCDF"])
        np.testing.assert_array_equal(matrix, [[0, 1, 2], [1, 0, 1], [2, 1, 0]])
        np.testing.assert_allclose(self.tools.pairwise_hamming(["ACDE", "ACDF"], normalized=True), [[0, 0.25], [0.25, 0]])
        for sequences in (["A", "AA"], [""], "ACDE"):
            with self.assertRaises(ValueError):
                self.tools.pairwise_hamming(sequences)

    def test_public_helper_has_no_private_runtime_imports_or_io(self):
        source = Path(self.tools.__file__).read_text()
        tree = ast.parse(source)
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        self.assertFalse(any(name and (name.startswith("scitmax") or name in {"os", "pathlib", "requests", "urllib"}) for name in imports))
        calls = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertFalse({"open", "eval", "exec"} & calls)


if __name__ == "__main__":
    unittest.main()
