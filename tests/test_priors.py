import importlib.util
import math
import unittest
from pathlib import Path
import numpy as np
import torch
from src.priors import EmbeddingPrior, gaussian_nll


class PriorTests(unittest.TestCase):
    def test_gaussian_nll(self):
        mu = torch.zeros(3, 4)
        self.assertAlmostEqual(gaussian_nll(mu, mu, mu).item(), 2 * math.log(2 * math.pi), places=5)
        self.assertAlmostEqual(gaussian_nll(mu, mu, torch.ones_like(mu)).item(), 2 * math.log(2 * math.pi) + 2, places=5)

    def test_sampling_and_gradients(self):
        x = torch.randn(8, 64)
        for stochastic in (False, True):
            model = EmbeddingPrior(64, stochastic)
            y = model.sample(x)
            torch.testing.assert_close(y.norm(dim=1), torch.ones(8), atol=1e-5, rtol=1e-5)
            y.sum().backward()
            self.assertIsNotNone(next(model.parameters()).grad)

    def test_pair_indices_and_digit_centering(self):
        root = Path(__file__).resolve().parents[1]
        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            return mod
        train = load('train_priors', root / 'scripts' / '05_train_priors.py')
        evaluate = load('eval_generation', root / 'scripts' / '06_generate_eval.py')
        np.testing.assert_array_equal(train.positions(np.array([3, 9]), np.array([1, 3, 9])), [1, 2])
        with self.assertRaises(ValueError): train.positions(np.array([4]), np.array([1, 3, 9]))
        y = np.repeat([0, 1], 3)
        a = np.array([0., 1., 2., 10., 11., 12.])[:, None]
        b = np.array([1., 2., 3., -5., -4., -3.])[:, None]
        self.assertAlmostEqual(evaluate.correlation_matrix(a, b, y, True)[0][0], 1.)


if __name__ == '__main__': unittest.main()
