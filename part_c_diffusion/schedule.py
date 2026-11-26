"""C.1 / C.2 / C.4 - Linear noise schedule, closed-form forward process, DDPM sampling (Alg. 2).

All tables are indexed by the real time step t = 0..T (index 0 is the clean image:
beta_0 = 0, alpha_bar_0 = 1), so the code reads exactly like the equations.
"""

import torch

from part_c_diffusion.config import CFG, DDPMConfig


class DDPM:
    def __init__(self, cfg: DDPMConfig = CFG, device="cpu"):
        self.T = cfg.T
        betas = torch.linspace(cfg.beta_start, cfg.beta_end, cfg.T, dtype=torch.float64)
        self.betas = torch.cat([torch.zeros(1, dtype=torch.float64), betas])  # beta_t, t=0..T
        self.alphas = 1.0 - self.betas  # alpha_t
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)  # alpha_bar_t
        self.to(device)

    def to(self, device):
        # schedule is built in float64, then stored in float32 on the target device
        for name in ("betas", "alphas", "alpha_bars"):
            setattr(self, name, getattr(self, name).float().to(device))
        return self

    @staticmethod
    def _bc(v):  # (N,) -> (N,1,1,1) for broadcasting over images
        return v.view(-1, 1, 1, 1)

    # ------------------------------------------------------------------ forward process (C.2)
    def q_sample(self, x0, t, eps):
        """x_t = sqrt(alpha_bar_t) x0 + sqrt(1 - alpha_bar_t) eps, t: (N,) long in 0..T."""
        ab = self._bc(self.alpha_bars[t])
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps

    def sample_timesteps(self, n, device):
        """t ~ Uniform{1, ..., T}."""
        return torch.randint(1, self.T + 1, (n,), device=device)

    # ------------------------------------------------------------------ reverse process (C.4)
    @torch.no_grad()
    def sample(self, unet, labels, generator=None, capture=()):
        """DDPM Algorithm 2. labels: (N,) class ids. Returns (x_0 in [-1,1], {t: x_t} for t in capture)."""
        n, device = labels.shape[0], labels.device
        x = torch.randn(n, 1, 28, 28, device=device, generator=generator)  # x_T ~ N(0, I)
        frames = {self.T: x.clone()} if self.T in capture else {}
        for t in range(self.T, 0, -1):
            t_batch = torch.full((n,), t, device=device, dtype=torch.long)
            eps = unet(x, t_batch, class_labels=labels).sample.float()
            a, ab, b = self.alphas[t], self.alpha_bars[t], self.betas[t]
            mean = (x - (1.0 - a) / (1.0 - ab).sqrt() * eps) / a.sqrt()
            if t > 1:  # sigma_t^2 = beta_t
                z = torch.randn(x.shape, device=device, generator=generator)
                x = mean + b.sqrt() * z
            else:  # z = 0 at the last step
                x = mean
            if t - 1 in capture:
                frames[t - 1] = x.clamp(-1, 1).clone()
        return x.clamp(-1.0, 1.0), frames


def to_unit(x):
    """[-1, 1] -> [0, 1] for display."""
    return (x + 1.0) / 2.0
