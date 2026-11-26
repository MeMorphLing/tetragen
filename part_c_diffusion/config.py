"""Part C hyper-parameters - verbatim from the assignment (Section 2.4)."""

from dataclasses import dataclass

from common.utils import smoke


@dataclass(frozen=True)
class DDPMConfig:
    T: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    n_classes: int = 40
    lr: float = 2e-4
    batch_size: int = 128
    epochs: int = 40
    # Exponential moving average of the weights, used for sampling (Ho et al. 2020, Sec. 4 / App. B).
    # It does not change the architecture, the loss or Algorithms 1-2; set to 0 to disable.
    ema_decay: float = 0.999
    samples_per_class: int = 8  # C.5: 40 x 8 grid
    show_t: tuple = (0, 100, 250, 500, 750, 999)
    sample_batch: int = 320
    seed: int = 42


CFG = smoke(DDPMConfig(), epochs=1, samples_per_class=1, sample_batch=40)
CKPT_NAME = "ddpm.pt"
