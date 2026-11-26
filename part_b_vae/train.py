"""B.3 - Train the VAE; log reconstruction, KL and their sum per epoch for train and test.

Run: python -m part_b_vae.train
"""

import torch

from common.data import load_uhat
from common.paths import CKPT, LOGS
from common.plots import line_plot
from common.utils import EpochLog, count_params, get_device, save_ckpt, seed_everything, timer, update_metrics
from part_b_vae.config import CFG, CKPT_NAME
from part_b_vae.model import VAE, neg_elbo


@torch.no_grad()
def evaluate(model, x, batch: int = 1024, seed: int = 0):
    """Mean negative ELBO (single-sample estimate, fixed noise seed) and its terms, nats/image."""
    model.eval()
    torch.manual_seed(seed)
    rec = kl = 0.0
    for i in range(0, len(x), batch):
        xb = x[i : i + batch]
        logits, mu, logvar = model(xb)
        _, r, k = neg_elbo(logits, xb, mu, logvar)
        rec += r.item() * len(xb)
        kl += k.item() * len(xb)
    n = len(x)
    return {"loss": (rec + kl) / n, "rec": rec / n, "kl": kl / n}


def main():
    seed_everything(CFG.seed)
    device = get_device()
    x_train, _, names = load_uhat("train")  # labels are not used in Part B
    x_test, _, _ = load_uhat("test")
    x_train, x_test = x_train.to(device), x_test.to(device)
    n = len(x_train)

    model = VAE(CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CFG.lr)
    log = EpochLog(LOGS / "vae_train.json")
    print(f"VAE parameters: {count_params(model):,} | train {n} / test {len(x_test)} | {len(names)} classes")

    with timer() as t:
        for epoch in range(1, CFG.epochs + 1):
            model.train()
            perm = torch.randperm(n, device=device)
            s_loss = s_rec = s_kl = 0.0
            for i in range(0, n, CFG.batch_size):
                xb = x_train[perm[i : i + CFG.batch_size]]
                logits, mu, logvar = model(xb)
                loss, rec, kl = neg_elbo(logits, xb, mu, logvar)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                b = len(xb)
                s_loss, s_rec, s_kl = s_loss + loss.item() * b, s_rec + rec.item() * b, s_kl + kl.item() * b
            te = evaluate(model, x_test)
            log.add(
                epoch=epoch,
                train_loss=s_loss / n,
                train_rec=s_rec / n,
                train_kl=s_kl / n,
                test_loss=te["loss"],
                test_rec=te["rec"],
                test_kl=te["kl"],
            )

    save_ckpt({"model": model.state_dict(), "config": CFG.__dict__, "class_names": names}, CKPT / CKPT_NAME)
    rows = log.rows
    for term, label in (("rec", "reconstruction (BCE, nats)"), ("kl", "KL (nats)"), ("loss", "negative ELBO (nats)")):
        line_plot(
            {"train": [r[f"train_{term}"] for r in rows], "test": [r[f"test_{term}"] for r in rows]},
            f"b_vae_{term}.png",
            ylabel=label,
            title=f"VAE {label} per epoch",
        )

    final = evaluate(model, x_test)
    print(f"Test negative ELBO: {final['loss']:.2f} = rec {final['rec']:.2f} + KL {final['kl']:.2f} nats")
    update_metrics(
        "part_b",
        params=count_params(model),
        final_train_loss=rows[-1]["train_loss"],
        train_minutes=t["minutes"],
        gpu=t["gpu"],
        n_train=n,
        n_test=len(x_test),
        n_classes=len(names),
        class_names=names,
        test_neg_elbo=final["loss"],
        test_rec=final["rec"],
        test_kl=final["kl"],
    )


if __name__ == "__main__":
    main()
