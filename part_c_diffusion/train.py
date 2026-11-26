"""C.3 - DDPM training (Algorithm 1) with L_simple, conditioned on the character label.

Run: python -m part_c_diffusion.train
"""

import copy

import torch
import torch.nn.functional as F

from common.data import load_uhat
from common.paths import CKPT, LOGS
from common.plots import line_plot
from common.utils import EpochLog, amp_ctx, count_params, get_device, save_ckpt, seed_everything, timer, update_metrics
from part_c_diffusion.config import CFG, CKPT_NAME
from part_c_diffusion.model import build_unet
from part_c_diffusion.schedule import DDPM


@torch.no_grad()
def ema_update(ema, model, decay: float):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm.detach(), 1.0 - decay)


def main():
    seed_everything(CFG.seed)
    device = get_device()
    x_train, y_train, names = load_uhat("train")
    x0_all = (x_train * 2.0 - 1.0).to(device)  # pixels rescaled to [-1, 1]
    y_all = y_train.to(device)
    n = len(x0_all)
    assert len(names) == CFG.n_classes, f"expected 40 character classes, found {len(names)}"

    ddpm = DDPM(CFG, device)
    unet = build_unet().to(device)
    ema = copy.deepcopy(unet).eval().requires_grad_(False) if CFG.ema_decay > 0 else None
    opt = torch.optim.Adam(unet.parameters(), lr=CFG.lr)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    log = EpochLog(LOGS / "ddpm_train.json")
    print(f"U-Net parameters: {count_params(unet):,} | train images: {n} | device: {device}")

    with timer() as t:
        for epoch in range(1, CFG.epochs + 1):
            unet.train()
            perm = torch.randperm(n, device=device)
            total = 0.0
            for i in range(0, n, CFG.batch_size):
                idx = perm[i : i + CFG.batch_size]
                x0, y = x0_all[idx], y_all[idx]  # sample x0 and its label
                ts = ddpm.sample_timesteps(len(x0), device)  # t ~ U{1..T}
                eps = torch.randn_like(x0)  # eps ~ N(0, I)
                with amp_ctx(device):
                    pred = unet(ddpm.q_sample(x0, ts, eps), ts, class_labels=y).sample
                loss = F.mse_loss(pred.float(), eps)  # L_simple
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if ema is not None:
                    ema_update(ema, unet, CFG.ema_decay)
                total += loss.item() * len(x0)
            log.add(epoch=epoch, loss=total / n)
            save_ckpt(
                {
                    "model": unet.state_dict(),
                    "ema": ema.state_dict() if ema else None,
                    "class_names": names,
                    "epoch": epoch,
                    "config": CFG.__dict__,
                },
                CKPT / CKPT_NAME,
            )

    line_plot(
        {"L_simple": [r["loss"] for r in log.rows]},
        "c_ddpm_loss.png",
        ylabel="MSE on noise",
        title="DDPM training loss (L_simple)",
    )
    update_metrics(
        "part_c",
        params=count_params(unet),
        final_train_loss=log.rows[-1]["loss"],
        train_minutes=t["minutes"],
        gpu=t["gpu"],
        n_train=n,
        class_names=names,
        ema_decay=CFG.ema_decay,
    )


if __name__ == "__main__":
    main()
