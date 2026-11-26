"""A.1 - Self-supervised MAE pre-training on the 16.2k EuroSAT training images (labels unused).

Run: python -m part_a_mae.pretrain
"""

import torch
from eurosat import patchify

from common.data import load_eurosat
from common.paths import CKPT, LOGS
from common.plots import line_plot
from common.utils import EpochLog, amp_ctx, count_params, get_device, save_ckpt, seed_everything, timer, update_metrics
from part_a_mae.config import CFG, CKPT_NAME
from part_a_mae.model import MAE


def main():
    seed_everything(CFG.seed)
    device = get_device()
    x_train, _ = load_eurosat("train")  # labels deliberately ignored
    patches = patchify(x_train).to(device)  # (N, 64, 192), fits in GPU memory
    n = patches.shape[0]

    model = MAE(CFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    log = EpochLog(LOGS / "mae_pretrain.json")
    print(f"MAE parameters: {count_params(model):,} | train images: {n} | device: {device}")

    with timer() as t:
        for epoch in range(1, CFG.epochs + 1):
            model.train()
            perm = torch.randperm(n, device=device)
            total = 0.0
            for i in range(0, n, CFG.batch_size):
                batch = patches[perm[i : i + CFG.batch_size]]
                with amp_ctx(device):
                    loss, _, _ = model(batch)  # new random mask every step
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item() * batch.shape[0]
            log.add(epoch=epoch, loss=total / n)

    save_ckpt({"model": model.state_dict(), "config": CFG.__dict__}, CKPT / CKPT_NAME)
    line_plot(
        {"masked-patch MSE": [r["loss"] for r in log.rows]},
        "a_mae_pretrain_loss.png",
        ylabel="MSE (masked patches)",
        title="MAE pre-training loss",
    )
    update_metrics(
        "part_a",
        params=count_params(model),
        final_train_loss=log.rows[-1]["loss"],
        train_minutes=t["minutes"],
        gpu=t["gpu"],
        n_train=n,
    )


if __name__ == "__main__":
    main()
