"""C.2 forward noising figure, C.5 40 x 8 sample grid and the denoising of one sample.

Run: python -m part_c_diffusion.sample
"""

import torch

from common.data import load_uhat
from common.paths import CKPT
from common.plots import image_rows
from common.utils import get_device, load_ckpt, seed_everything
from part_c_diffusion.config import CFG, CKPT_NAME
from part_c_diffusion.model import build_unet
from part_c_diffusion.schedule import DDPM, to_unit


def load_unet(device):
    ck = load_ckpt(CKPT / CKPT_NAME, device)
    unet = build_unet().to(device)
    unet.load_state_dict(ck["ema"] if ck.get("ema") else ck["model"])
    return unet.eval(), ck["class_names"]


@torch.no_grad()
def generate(unet, ddpm, labels, seed: int, batch: int = CFG.sample_batch, capture=()):
    g = torch.Generator(device=labels.device).manual_seed(seed)
    outs, frames = [], {}
    for i in range(0, len(labels), batch):
        x, fr = ddpm.sample(unet, labels[i : i + batch], generator=g, capture=capture)
        outs.append(x)
        frames = frames or fr
    return torch.cat(outs), frames


def forward_noising_figure(ddpm, device):
    x_train, y_train, names = load_uhat("train")
    x0 = (x_train[:1] * 2 - 1).to(device)
    g = torch.Generator(device=device).manual_seed(CFG.seed)
    eps = torch.randn(x0.shape, device=device, generator=g)
    frames = [ddpm.q_sample(x0, torch.tensor([t], device=device), eps) for t in CFG.show_t]
    image_rows(
        [to_unit(torch.cat(frames)).clamp(0, 1)],
        "c_ddpm_forward_noising.png",
        col_titles=[f"t={t}" for t in CFG.show_t],
        row_labels=[names[int(y_train[0])]],
    )


def main():
    seed_everything(CFG.seed)
    device = get_device()
    ddpm = DDPM(CFG, device)
    forward_noising_figure(ddpm, device)

    unet, names = load_unet(device)
    k = CFG.samples_per_class
    labels = torch.arange(len(names), device=device).repeat_interleave(k)
    samples, _ = generate(unet, ddpm, labels, seed=CFG.seed)
    rows = [to_unit(samples[c * k : (c + 1) * k]) for c in range(len(names))]
    image_rows(rows, "c_ddpm_samples_40x8.png", row_labels=names, cell=0.9, label_size=8)

    # denoising of one sample at t in {999, 750, 500, 250, 100, 0}
    show = sorted(CFG.show_t, reverse=True)
    _, frames = generate(unet, ddpm, torch.tensor([0], device=device), seed=CFG.seed + 1, capture=set(show))
    image_rows(
        [to_unit(torch.cat([frames[t] for t in show]))],
        "c_ddpm_denoising.png",
        col_titles=[f"t={t}" for t in show],
        row_labels=[names[0]],
    )


if __name__ == "__main__":
    main()
