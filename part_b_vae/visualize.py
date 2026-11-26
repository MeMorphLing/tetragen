"""B.4 - (a) 16 test reconstructions, (b) 64 samples from N(0,I), (c) latent interpolation.

Run: python -m part_b_vae.visualize
"""

import torch

from common.data import load_uhat
from common.paths import CKPT
from common.plots import image_grid, image_rows
from common.utils import get_device, load_ckpt, seed_everything
from part_b_vae.config import CFG, CKPT_NAME
from part_b_vae.model import VAE


def load_vae(device):
    ck = load_ckpt(CKPT / CKPT_NAME, device)
    model = VAE(CFG).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["class_names"]


@torch.no_grad()
def reconstruct(model, x):
    """Decode the posterior mean (deterministic, standard for showing reconstructions)."""
    mu, _ = model.encode(x)
    return torch.sigmoid(model.decode(mu))


@torch.no_grad()
def interpolate(model, x_a, x_b, steps: int = CFG.n_interp):
    """Decode `steps` equally spaced points on the line between mu(x_a) and mu(x_b)."""
    mu_a, _ = model.encode(x_a[None])
    mu_b, _ = model.encode(x_b[None])
    w = torch.linspace(0, 1, steps, device=mu_a.device)[:, None]
    return torch.sigmoid(model.decode((1 - w) * mu_a + w * mu_b))


def first_of_class(labels, c: int) -> int:
    return int(torch.nonzero(labels == c)[0, 0])


def main():
    seed_everything(CFG.seed)
    device = get_device()
    model, names = load_vae(device)
    x_test, y_test, _ = load_uhat("test")
    x_test = x_test.to(device)

    # (a) 16 test images (spread over classes) and their reconstructions
    idx = torch.tensor([first_of_class(y_test, c) for c in range(0, 40, 40 // 16)][:16])
    image_rows(
        [x_test[idx], reconstruct(model, x_test[idx])],
        "b_vae_reconstructions.png",
        row_labels=["test image", "reconstruction"],
        col_titles=[names[int(y_test[i])] for i in idx],
    )

    # (b) 64 new characters from the prior
    g = torch.Generator(device=device).manual_seed(CFG.seed)
    image_grid(model.sample(64, device, generator=g), "b_vae_samples.png", nrow=8)

    # (c) interpolation between two different characters (several pairs; the first is the main figure)
    pairs = [(0, 20), (5, 30), (12, 35)]
    rows, labels = [], []
    for a, b in pairs:
        ia, ib = first_of_class(y_test, a), first_of_class(y_test, b)
        rows.append(interpolate(model, x_test[ia], x_test[ib]))
        labels.append(f"{names[a]} -> {names[b]}")
    image_rows(
        rows[:1],
        "b_vae_interpolation.png",
        row_labels=labels[:1],
        col_titles=[f"{w:.2f}" for w in torch.linspace(0, 1, CFG.n_interp).tolist()],
    )
    image_rows(rows, "b_vae_interpolation_pairs.png", row_labels=labels)


if __name__ == "__main__":
    main()
