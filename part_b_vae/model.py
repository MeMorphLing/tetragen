"""Convolutional VAE with a Bernoulli decoder - exact architecture of Section 2.3."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from part_b_vae.config import CFG, VAEConfig


class VAE(nn.Module):
    def __init__(self, cfg: VAEConfig = CFG):
        super().__init__()
        d = cfg.latent_dim
        # encoder q_phi(z|x)
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),
            nn.ReLU(),  # 28 -> 14
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),  # 14 -> 7
            nn.Flatten(),  # 64*7*7
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, d)
        self.fc_logvar = nn.Linear(64 * 7 * 7, d)
        # decoder p_theta(x|z): one Bernoulli logit per pixel
        self.dec_fc = nn.Linear(d, 64 * 7 * 7)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),  # 14 -> 28 (logits)
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.dec(self.dec_fc(z).view(-1, 64, 7, 7))

    @staticmethod
    def reparameterise(mu, logvar):
        """B.1: z = mu + sigma * eps, sigma = exp(0.5 * log sigma^2), eps ~ N(0, I)."""
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterise(mu, logvar)), mu, logvar

    @torch.no_grad()
    def sample(self, n: int, device, generator=None):
        z = torch.randn(n, self.fc_mu.out_features, device=device, generator=generator)
        return torch.sigmoid(self.decode(z))


def kl_divergence(mu, logvar):
    """Closed-form KL(q(z|x) || N(0,I)) per image: -1/2 sum(1 + log s^2 - mu^2 - s^2).

    Written as 1/2 sum(mu^2 + (exp(l) - 1) - l) with expm1, which is algebraically identical but
    avoids float32 cancellation near l = 0 (the naive form can return values like -1e-8)."""
    return 0.5 * torch.sum(mu.pow(2) + torch.expm1(logvar) - logvar, dim=1)


def neg_elbo(logits, x, mu, logvar):
    """B.2: per-image terms in nats. Returns (loss, reconstruction, kl), each a batch mean."""
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=(1, 2, 3))
    kl = kl_divergence(mu, logvar)
    return (rec + kl).mean(), rec.mean(), kl.mean()
