"""A.3 / A.4 - Frozen MAE encoder + linear probe trained on 160 labelled images (16 per class).

Run: python -m part_a_mae.classifier
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from eurosat import few_label_indices, patchify

from common.data import EUROSAT_CLASSES, load_eurosat
from common.paths import CKPT, LOGS
from common.plots import confusion_matrix_plot
from common.utils import EpochLog, get_device, save_ckpt, seed_everything, update_metrics
from part_a_mae.config import CFG, PROBE_NAME
from part_a_mae.reconstruct import load_mae


@torch.no_grad()
def extract_features(model, images: torch.Tensor, device, batch: int = 512) -> torch.Tensor:
    feats = [model.features(patchify(images[i : i + batch]).to(device)).float() for i in range(0, len(images), batch)]
    return torch.cat(feats)


def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, k: int) -> torch.Tensor:
    cm = torch.zeros(k, k, dtype=torch.long)
    cm.index_put_((y_true.cpu(), y_pred.cpu()), torch.ones_like(y_true.cpu()), accumulate=True)
    return cm


def top_confusions(cm: torch.Tensor, names, n: int = 5):
    off = cm.clone().fill_diagonal_(0)
    vals, flat = off.flatten().topk(n)
    return [
        {"true": names[i // len(names)], "pred": names[i % len(names)], "count": int(v)}
        for v, i in zip(vals.tolist(), flat.tolist())
    ]


def train_probe(f_train, y_train, f_test, log_name: str):
    """nn.Linear(192, 10), cross-entropy, AdamW lr 1e-3, 200 epochs, all 160 images in one batch."""
    probe = nn.Linear(CFG.enc_dim, CFG.n_classes).to(f_train.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=CFG.clf_lr)
    log = EpochLog(LOGS / log_name)
    for epoch in range(1, CFG.clf_epochs + 1):
        loss = F.cross_entropy(probe(f_train), y_train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch % 20 == 0 or epoch == CFG.clf_epochs:
            log.add(epoch=epoch, loss=loss.item())
    with torch.no_grad():
        return probe, probe(f_test).argmax(1)


def main():
    seed_everything(CFG.seed)
    device = get_device()
    x_train, y_train = load_eurosat("train")
    x_test, y_test = load_eurosat("test")
    few = few_label_indices(y_train)  # fixed 160 images, 16 per class
    assert len(few) == 16 * CFG.n_classes

    encoder = load_mae(device)  # frozen: eval() + no_grad
    for p in encoder.parameters():
        p.requires_grad_(False)
    f_train = extract_features(encoder, x_train[few], device)
    f_test = extract_features(encoder, x_test, device)
    y_few, y_test_d = y_train[few].to(device), y_test.to(device)

    # (1) primary result: linear probe on the raw mean-pooled features, exactly as in A.3
    probe, pred = train_probe(f_train, y_few, f_test, "mae_probe.json")
    acc = (pred == y_test_d).float().mean().item()
    cm = confusion_matrix(y_test_d, pred, CFG.n_classes)
    per_class = (cm.diag().float() / cm.sum(1).clamp(min=1)).tolist()
    print(f"Few-label linear probe test accuracy: {acc:.4f} on {len(y_test)} images (chance 0.10)")

    # (2) additional result: same probe after per-dimension standardisation of the features, i.e. the
    # BatchNorm-without-affine that the MAE paper puts before its linear probe (He et al. 2022, App. A.2).
    # Statistics come from the 160 labelled training features only; the classifier is still linear.
    mu, sd = f_train.mean(0, keepdim=True), f_train.std(0, keepdim=True).clamp(min=1e-6)
    _, pred_std = train_probe((f_train - mu) / sd, y_few, (f_test - mu) / sd, "mae_probe_standardised.json")
    acc_std = (pred_std == y_test_d).float().mean().item()
    print(f"Same probe on standardised features (MAE-paper protocol): {acc_std:.4f}")

    save_ckpt({"probe": probe.state_dict()}, CKPT / PROBE_NAME)
    confusion_matrix_plot(
        cm,
        EUROSAT_CLASSES,
        "a_mae_confusion_matrix.png",
        f"Linear probe on frozen MAE encoder (160 labels) - acc {acc:.1%}",
    )
    update_metrics(
        "part_a",
        test_accuracy=acc,
        test_accuracy_standardised=acc_std,
        n_test=len(y_test),
        n_labelled=len(few),
        confusion_matrix=cm.tolist(),
        per_class_accuracy=dict(zip(EUROSAT_CLASSES, per_class)),
        top_confusions=top_confusions(cm, EUROSAT_CLASSES),
    )


if __name__ == "__main__":
    main()
