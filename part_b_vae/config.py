"""Part B hyper-parameters - verbatim from the assignment (Section 2.3)."""

from dataclasses import dataclass

from common.utils import smoke


@dataclass(frozen=True)
class VAEConfig:
    latent_dim: int = 16
    lr: float = 1e-3
    batch_size: int = 128
    epochs: int = 30
    n_interp: int = 10  # B.4c: 10 equally spaced points (endpoints included)
    seed: int = 42


CFG = smoke(VAEConfig(), epochs=2)
CKPT_NAME = "vae.pt"
