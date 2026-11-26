"""Masked autoencoder (He et al., 2022) with the exact architecture of Section 2.2.

Implementation choices inside the spec (documented in the README):
  * nn.TransformerEncoderLayer with norm_first=True (pre-norm, as in ViT/MAE; this is why the
    encoder is "followed by LayerNorm"), GELU activation and dropout 0 (MAE uses no dropout).
"""

import torch
import torch.nn as nn

from part_a_mae.config import CFG, MAEConfig


def transformer(dim: int, heads: int, ff: int, depth: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        dim, heads, ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


def random_masking(x: torch.Tensor, keep: int):
    """Per-image random subset of `keep` tokens, re-drawn on every call.

    x: (N, L, D) -> visible (N, keep, D), mask (N, L) with 1 = masked, ids_restore (N, L)
    """
    n, length, dim = x.shape
    ids_shuffle = torch.rand(n, length, device=x.device).argsort(dim=1)  # random permutation
    ids_restore = ids_shuffle.argsort(dim=1)  # its inverse
    ids_keep = ids_shuffle[:, :keep]
    visible = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, dim))
    mask = torch.ones(n, length, device=x.device)
    mask[:, :keep] = 0
    mask = torch.gather(mask, 1, ids_restore)  # back to patch order
    return visible, mask, ids_restore


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the masked patches only (mask: 1 = masked)."""
    per_patch = ((pred.float() - target.float()) ** 2).mean(dim=-1)  # (N, L), fp32
    return (per_patch * mask).sum() / mask.sum()


class MAE(nn.Module):
    def __init__(self, cfg: MAEConfig = CFG):
        super().__init__()
        self.cfg = cfg
        # encoder
        self.patch_embed = nn.Linear(cfg.patch_dim, cfg.enc_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.n_patches, cfg.enc_dim))
        self.encoder = transformer(cfg.enc_dim, cfg.enc_heads, cfg.enc_ff, cfg.enc_depth)
        self.enc_norm = nn.LayerNorm(cfg.enc_dim)
        # decoder
        self.dec_embed = nn.Linear(cfg.enc_dim, cfg.dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.dec_dim))
        self.dec_pos_embed = nn.Parameter(torch.zeros(1, cfg.n_patches, cfg.dec_dim))
        self.decoder = transformer(cfg.dec_dim, cfg.dec_heads, cfg.dec_ff, cfg.dec_depth)
        self.dec_pred = nn.Linear(cfg.dec_dim, cfg.patch_dim)
        self._init_weights()

    def _init_weights(self):
        for p in (self.pos_embed, self.mask_token, self.dec_pos_embed):
            nn.init.normal_(p, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ encoder
    def encode(self, patches: torch.Tensor, mask: bool = True):
        """patches (N,64,192). With mask=True only 16 random patches are encoded."""
        x = self.patch_embed(patches) + self.pos_embed
        if mask:
            x, m, ids_restore = random_masking(x, self.cfg.keep)
        else:
            m = torch.zeros(x.shape[:2], device=x.device)
            ids_restore = torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1)
        return self.enc_norm(self.encoder(x)), m, ids_restore

    # ------------------------------------------------------------------ decoder
    def decode(self, latent: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.dec_embed(latent)  # (N, 16, 128)
        n, n_vis, dim = x.shape
        n_mask = ids_restore.shape[1] - n_vis
        x = torch.cat([x, self.mask_token.expand(n, n_mask, dim)], dim=1)  # (N, 64, 128) shuffled
        x = torch.gather(x, 1, ids_restore.unsqueeze(-1).expand(-1, -1, dim))  # patch order
        x = self.decoder(x + self.dec_pos_embed)
        return self.dec_pred(x)  # (N, 64, 192)

    def forward(self, patches: torch.Tensor):
        """Returns (loss on masked patches, predicted patches, mask)."""
        latent, mask, ids_restore = self.encode(patches, mask=True)
        pred = self.decode(latent, ids_restore)
        return masked_mse(pred, patches, mask), pred, mask

    @torch.no_grad()
    def features(self, patches: torch.Tensor) -> torch.Tensor:
        """All 64 patches, no masking, mean of encoder outputs -> (N, 192)."""
        latent, _, _ = self.encode(patches, mask=False)
        return latent.mean(dim=1)
