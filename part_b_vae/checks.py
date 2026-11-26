"""Correctness check (Section 3.6): KL is never negative and is 0 at mu=0, log sigma^2=0.

Run: python -m part_b_vae.checks
"""

import torch

from part_b_vae.config import CFG
from part_b_vae.model import VAE, kl_divergence


def main():
    torch.manual_seed(0)
    d = CFG.latent_dim
    scale = torch.logspace(-4, 1, 100_000)[:, None]  # from ~0 to large deviations
    mu = torch.randn(100_000, d) * scale
    logvar = torch.randn(100_000, d) * scale
    kl = kl_divergence(mu, logvar)
    zero = kl_divergence(torch.zeros(4, d), torch.zeros(4, d))
    assert (kl >= 0).all(), "negative KL"
    assert torch.all(zero == 0), "KL(0,0) != 0"

    model = VAE(CFG)
    logits, m, lv = model(torch.rand(8, 1, 28, 28))
    assert logits.shape == (8, 1, 28, 28) and m.shape == lv.shape == (8, d)

    print(f"[VAE] KL over 100,000 random (mu, log s^2): min={kl.min().item():.3e} >= 0: True")
    print(f"[VAE] KL at mu=0, log s^2=0: {zero.abs().tolist()} (exactly 0): True")
    print("[VAE] shapes: x (8,1,28,28) -> mu, logvar (8,16) -> logits (8,1,28,28): True")


if __name__ == "__main__":
    main()
