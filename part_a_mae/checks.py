"""Correctness check (Section 3.6): exactly 48 of 64 patches masked per image, loss only on them.

Run: python -m part_a_mae.checks
"""

import torch

from part_a_mae.config import CFG
from part_a_mae.model import MAE, masked_mse, random_masking


def main():
    torch.manual_seed(0)
    x = torch.randn(512, CFG.n_patches, CFG.patch_dim)

    # 1) exactly 48 masked / 16 visible in every image, different masks per image and per call
    vis, mask, ids_restore = random_masking(x, CFG.keep)
    _, mask2, _ = random_masking(x, CFG.keep)
    assert vis.shape == (512, 16, CFG.patch_dim)
    assert (mask.sum(1) == 48).all(), "not exactly 48 masked patches"
    distinct = len({tuple(r) for r in mask.int().tolist()})
    assert distinct > 500 and not torch.equal(mask, mask2), "mask not re-drawn per image/step"
    # visible tokens are exactly the unmasked patches
    kept = torch.gather(x, 1, ids_restore.argsort(1)[:, : CFG.keep, None].expand(-1, -1, CFG.patch_dim))
    assert torch.equal(kept, vis)

    # 2) loss ignores visible patches: changing predictions there leaves the loss unchanged
    pred, target = torch.randn_like(x), torch.randn_like(x)
    base = masked_mse(pred, target, mask)
    tampered = pred + (1 - mask).unsqueeze(-1) * 1e3
    assert torch.allclose(base, masked_mse(tampered, target, mask))
    manual = ((pred - target) ** 2).mean(-1)[mask.bool()].mean()
    assert torch.allclose(base, manual)

    # 3) end-to-end on the model
    model = MAE(CFG).eval()
    with torch.no_grad():
        _, _, m = model(x[:64])
    assert (m.sum(1) == 48).all()

    print(
        "[MAE] masked patches per image: min=48 max=48 (all 512 images), "
        f"{distinct}/512 distinct masks, new mask every call: True"
    )
    print(
        "[MAE] loss on masked patches only: changing visible predictions by 1e3 changes loss by "
        f"{abs(masked_mse(tampered, target, mask) - base).item():.1e}; matches manual masked mean: True"
    )


if __name__ == "__main__":
    main()
