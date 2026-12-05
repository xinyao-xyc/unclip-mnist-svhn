"""Focused checks of decoder dimensions and the Gaussian KL calculation."""
import unittest
import tempfile
from pathlib import Path

import torch
from src.decoders import ImageDecoder, Posterior, file_sha256, kl_per_dimension, reconstruction_loss
from src.encoders import MNISTEncoder, SVHNEncoder


class DecoderTests(unittest.TestCase):
    def test_shapes_and_gradients_for_both_domains(self):
        for domain, shape in [('mnist', (1, 28, 28)), ('svhn', (3, 32, 32))]:
            with self.subTest(domain=domain):
                image = torch.rand(2, *shape)
                embedding = torch.randn(2, 64)
                posterior = Posterior(domain, 64, 16)
                d1, d2 = ImageDecoder(domain, 64), ImageDecoder(domain, 64, 16)
                mu, logvar = posterior(image, embedding)
                self.assertEqual(mu.shape, (2, 16))
                self.assertEqual(logvar.shape, (2, 16))
                pred1, pred2 = d1(embedding), d2(embedding, mu)
                self.assertEqual(pred1.shape, image.shape)
                self.assertEqual(pred2.shape, image.shape)
                self.assertTrue(torch.all((pred2 >= 0) & (pred2 <= 1)))
                (pred1.mean() + pred2.mean() + kl_per_dimension(mu, logvar).mean()).backward()
                self.assertIsNotNone(next(posterior.parameters()).grad)
                self.assertIsNotNone(next(d2.parameters()).grad)

    def test_kl_standard_normal_and_known_shift(self):
        mu = torch.tensor([[0., 2.]])
        logvar = torch.zeros_like(mu)
        torch.testing.assert_close(kl_per_dimension(mu, logvar), torch.tensor([[0., 2.]]))

    def test_invalid_domain_is_rejected(self):
        with self.assertRaises(ValueError):
            ImageDecoder('invalid')
        with self.assertRaises(ValueError):
            Posterior('invalid')

    def test_fingerprint_changes_with_file_content(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'embedding.npz'
            path.write_bytes(b'first')
            first = file_sha256(path)
            path.write_bytes(b'second')
            self.assertNotEqual(first, file_sha256(path))

    def test_prescribed_architectures_and_reduction(self):
        self.assertIsInstance(Posterior('mnist').features, MNISTEncoder)
        self.assertIsInstance(Posterior('svhn').features, SVHNEncoder)
        self.assertEqual(len([m for m in ImageDecoder('mnist').modules() if isinstance(m, torch.nn.ConvTranspose2d)]), 3)
        output = torch.full((2, 1, 28, 28), 0.5)
        target = torch.zeros_like(output)
        self.assertAlmostEqual(reconstruction_loss('mnist', output, target).item(), 784 * 0.69314718, places=3)
        output = torch.ones(2, 3, 32, 32)
        self.assertAlmostEqual(reconstruction_loss('svhn', output, torch.zeros_like(output)).item(), 3072)


if __name__ == '__main__':
    unittest.main()
