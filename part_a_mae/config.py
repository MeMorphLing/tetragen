"""Part A hyper-parameters - every value is taken verbatim from the assignment (Section 2.2)."""

from dataclasses import dataclass

from common.utils import smoke


@dataclass(frozen=True)
class MAEConfig:
    # data / patches: 64x64 image -> 8x8 grid of 8x8x3 patches
    n_patches: int = 64
    patch_dim: int = 192  # 8*8*3
    keep: int = 16  # 75 % masking -> 48 masked, 16 visible
    # encoder: 6 x TransformerEncoderLayer(192, 3 heads, ff 768) + LayerNorm
    enc_dim: int = 192
    enc_depth: int = 6
    enc_heads: int = 3
    enc_ff: int = 768
    # decoder: Linear(192,128), mask token, pos-emb(128), 2 x layer(128, 4 heads), Linear(128,192)
    dec_dim: int = 128
    dec_depth: int = 2
    dec_heads: int = 4
    dec_ff: int = 512  # not specified in the brief; standard 4x width
    # A.1 pre-training
    lr: float = 5e-4
    weight_decay: float = 0.05
    batch_size: int = 256
    epochs: int = 100
    # A.3 few-label linear probe
    clf_lr: float = 1e-3
    clf_epochs: int = 200
    n_classes: int = 10
    seed: int = 42


CFG = smoke(MAEConfig(), epochs=2, clf_epochs=20)
CKPT_NAME = "mae.pt"
PROBE_NAME = "mae_linear_probe.pt"
