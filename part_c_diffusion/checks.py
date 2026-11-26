"""Correctness check (Section 3.6): alpha_bar_T ~ 4e-5 and x_999 is (statistically) pure noise.

Run: python -m part_c_diffusion.checks
"""

import torch

from part_c_diffusion.config import CFG
from part_c_diffusion.model import build_unet
from part_c_diffusion.schedule import DDPM


def main():
    torch.manual_seed(0)
    ddpm = DDPM(CFG)
    ab_T = ddpm.alpha_bars[CFG.T].item()
    assert 3e-5 < ab_T < 5e-5, ab_T
    assert ddpm.alpha_bars[0] == 1 and torch.all(ddpm.alpha_bars[1:] < ddpm.alpha_bars[:-1])

    # a structured image (bright square on black, in [-1, 1]) noised to t = 999
    x0 = -torch.ones(256, 1, 28, 28)
    x0[:, :, 8:20, 8:20] = 1.0
    eps = torch.randn_like(x0)
    xt = ddpm.q_sample(x0, torch.full((256,), 999), eps)
    corr = torch.corrcoef(torch.stack([xt.flatten(), x0.flatten()]))[0, 1].item()
    corr_eps = torch.corrcoef(torch.stack([xt.flatten(), eps.flatten()]))[0, 1].item()
    assert abs(xt.mean()) < 0.05 and abs(xt.std() - 1) < 0.05 and abs(corr) < 0.02

    unet = build_unet()
    out = unet(torch.randn(2, 1, 28, 28), torch.tensor([1, 1000]), class_labels=torch.tensor([0, 39])).sample
    assert out.shape == (2, 1, 28, 28)

    print(f"[DDPM] alpha_bar_T = {ab_T:.3e} (expected ~4e-5); sqrt(alpha_bar_T) = {ab_T**0.5:.4f}")
    print(
        f"[DDPM] x_999 statistics: mean={xt.mean().item():+.4f}, std={xt.std().item():.4f}, "
        f"corr(x_999, x_0)={corr:+.4f}, corr(x_999, eps)={corr_eps:.4f} -> pure noise: True"
    )
    print("[DDPM] forward-noising figure: results/figures/c_ddpm_forward_noising.png (t=999 panel)")


if __name__ == "__main__":
    main()
