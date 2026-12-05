"""Conditional image decoders and the posterior used by the Step 3 VAE."""
import torch
from torch import nn
import hashlib
from src.encoders import MNISTEncoder, SVHNEncoder


def file_sha256(path):
    """Fingerprint an input artifact so decoder and embedding versions cannot drift."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class ImageDecoder(nn.Module):
    """Decode an embedding, optionally concatenated with a residual latent."""

    def __init__(self, domain, embedding_dim=64, z_dim=0):
        super().__init__()
        if domain not in ('mnist', 'svhn'):
            raise ValueError(f'unknown domain: {domain}')
        channels = 1 if domain == "mnist" else 3
        self.domain = domain
        self.net = nn.Sequential(nn.Linear(embedding_dim + z_dim, 128 * 4 * 4), nn.ReLU())
        self.image = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, channels, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, embedding, z=None):
        if z is not None:
            embedding = torch.cat((embedding, z), dim=1)
        h = self.net(embedding).reshape(-1, 128, 4, 4)
        out = self.image(h)
        return out[:, :, 2:30, 2:30] if self.domain == 'mnist' else out


class Posterior(nn.Module):
    """q(z | image, embedding), producing mean and log variance."""

    def __init__(self, domain, embedding_dim=64, z_dim=16):
        super().__init__()
        if domain not in ('mnist', 'svhn'):
            raise ValueError(f'unknown domain: {domain}')
        encoder = MNISTEncoder if domain == 'mnist' else SVHNEncoder
        self.features = encoder(dim=embedding_dim, normalize=False)
        self.head = nn.Linear(2 * embedding_dim, 2 * z_dim)

    def forward(self, x, embedding):
        mu, logvar = self.head(torch.cat((self.features(x), embedding), dim=1)).chunk(2, dim=1)
        return mu, logvar.clamp(-12, 12)


def kl_per_dimension(mu, logvar):
    return 0.5 * (mu.square() + logvar.exp() - 1 - logvar)


def reconstruction_loss(domain, output, target):
    """Pixel-summed reconstruction loss, averaged over the batch."""
    if domain == 'mnist':
        loss = torch.nn.functional.binary_cross_entropy(output, target, reduction='none')
    elif domain == 'svhn':
        loss = (output - target).square()
    else:
        raise ValueError(f'unknown domain: {domain}')
    return loss.flatten(1).sum(1).mean()
