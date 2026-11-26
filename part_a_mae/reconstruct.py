"""A.2 - Masked input / reconstruction / original for 8 test images (one per class where possible).

Run: python -m part_a_mae.reconstruct
"""

import torch
from eurosat import patchify, unpatchify

from common.data import EUROSAT_CLASSES, load_eurosat
from common.paths import CKPT
from common.plots import image_rows
from common.utils import get_device, load_ckpt, seed_everything
from part_a_mae.config import CFG, CKPT_NAME
from part_a_mae.model import MAE

GREY = 0.5


def load_mae(device) -> MAE:
    model = MAE(CFG).to(device)
    model.load_state_dict(load_ckpt(CKPT / CKPT_NAME, device)["model"])
    return model.eval()


@torch.no_grad()
def reconstruct(model: MAE, images: torch.Tensor):
    """images (N,3,64,64) -> masked input, reconstruction (visible + predicted), mask (N,64)."""
    patches = patchify(images)
    _, pred, mask = model(patches)
    m = mask.unsqueeze(-1).bool()
    masked_in = torch.where(m, torch.full_like(patches, GREY), patches)
    recon = torch.where(m, pred.float(), patches)  # paste predictions into masked slots
    return unpatchify(masked_in), unpatchify(recon).clamp(0, 1), mask


def pick_examples(labels: torch.Tensor, n: int = 8) -> torch.Tensor:
    """First test image of n different classes (deterministic, covers the variety of land cover)."""
    return torch.stack([torch.nonzero(labels == c)[0, 0] for c in range(n)])


def main():
    seed_everything(CFG.seed)
    device = get_device()
    x_test, y_test = load_eurosat("test")
    idx = pick_examples(y_test)
    model = load_mae(device)
    masked, recon, mask = reconstruct(model, x_test[idx].to(device))
    assert (mask.sum(1) == 48).all()
    image_rows(
        [masked, recon, x_test[idx]],
        "a_mae_reconstructions.png",
        row_labels=["masked input\n(75% grey)", "reconstruction", "original"],
        col_titles=[EUROSAT_CLASSES[int(y_test[i])] for i in idx],
        cell=1.6,
    )


if __name__ == "__main__":
    main()
