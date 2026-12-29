import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cifar import rbf_mmd2, rotate_batch, score_ood, sliced_wasserstein
from common import binary_metrics, ece_binary
from fashion import FashionNet, min_norm_fit, participation_ratio, prune
from language import factorized_linear
from tabular import SharedFieldNet, laplace_draws


class ResearchPrimitiveTests(unittest.TestCase):
    def test_distribution_distances(self):
        x = np.array([[0., 0.], [1., 1.]])
        directions = np.eye(2)
        self.assertAlmostEqual(sliced_wasserstein(x, x, directions), 0)
        self.assertAlmostEqual(sliced_wasserstein(x, x + 1, directions), 1)
        self.assertAlmostEqual(rbf_mmd2(x, x, 1), 0)
        with self.assertRaises(ValueError):
            sliced_wasserstein(x, x[:1], directions)

    def test_rotation_zero_is_identity(self):
        x = torch.rand(3, 3, 32, 32)
        self.assertTrue(torch.allclose(x, rotate_batch(x, torch.zeros(3)), atol=1e-6))

    def test_ood_threshold_uses_validation_only(self):
        result = score_ood(np.array([0.7, 0.8, 0.9]), np.array([0.8, 0.9]), np.array([0.1, 0.2]))
        self.assertEqual(result["auroc"], 1.0)
        self.assertEqual(result["test_ood_accept_rate"], 0.0)
        self.assertAlmostEqual(result["threshold_validation_5pct"], 0.71)

    def test_participation_ratio_of_isotropic_data(self):
        points = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        self.assertAlmostEqual(participation_ratio(points)[0], 2)
        self.assertAlmostEqual(participation_ratio(points * 3)[0], 2)
        with self.assertRaises(ValueError):
            participation_ratio(np.zeros((3, 2)))

    def test_pruning_removes_exact_number_and_preserves_input_model(self):
        model = FashionNet(16)
        baseline = torch.cat([p.detach().flatten() for n, p in model.named_parameters() if n.endswith("weight")])
        after = prune(model, 0.5, "magnitude", 1)
        values = torch.cat([p.detach().flatten() for n, p in after.named_parameters() if n.endswith("weight")])
        self.assertEqual(int((values == 0).sum()), round(len(values) * 0.5))
        original = torch.cat([p.detach().flatten() for n, p in model.named_parameters() if n.endswith("weight")])
        self.assertTrue(torch.equal(original, baseline))

    def test_minimum_norm_interpolates(self):
        x = np.array([[1., 0., 1.], [0., 1., 1.]])
        y = np.array([1., -1.])
        coefficients = min_norm_fit(x, y)
        np.testing.assert_allclose(x @ coefficients, y, atol=1e-10)
        np.testing.assert_allclose(coefficients, [1., -1., 0.], atol=1e-10)

    def test_factorization_and_bias(self):
        left = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        right = torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.]])
        bias = torch.tensor([1., 0., -1.])
        x = torch.tensor([[1., 2., 3., 4.]])
        output = factorized_linear(left, right, bias)(x)
        self.assertTrue(torch.allclose(output, x @ right.T @ left.T + bias))
        with self.assertRaises(ValueError):
            factorized_linear(left, right[:1], bias)

    def test_zero_field_integrators_agree(self):
        euler = SharedFieldNet(3, 4, "euler")
        heun = SharedFieldNet(3, 4, "heun")
        with torch.no_grad():
            euler.field.weight.zero_()
            euler.field.bias.zero_()
        heun.load_state_dict(euler.state_dict())
        x = torch.randn(4, 3)
        self.assertTrue(torch.allclose(euler(x), heun(x)))

    def test_laplace_objective_and_draws(self):
        x = np.array([[1., -2.], [1., -1.], [1., 1.], [1., 2.]])
        y = np.array([0, 0, 1, 1])
        theta, samples = laplace_draws(x, y, 20, 1)
        np.testing.assert_allclose(x.T @ (expit(x @ theta) - y) + theta, 0, atol=1e-3)
        self.assertEqual(samples.shape, (20, 2))
        expected = LogisticRegression(C=1., fit_intercept=False, max_iter=2000).fit(x, y).coef_[0]
        np.testing.assert_allclose(theta, expected)

    def test_binary_calibration_metrics_and_invalid_values(self):
        y = np.array([0, 1])
        p = np.array([0.1, 0.9])
        metrics = binary_metrics(y, p)
        self.assertAlmostEqual(metrics["brier"], 0.01)
        self.assertAlmostEqual(metrics["ece_10"], 0.1)
        with self.assertRaises(ValueError):
            ece_binary(y, np.array([np.nan, 0.9]))


if __name__ == "__main__":
    unittest.main()
