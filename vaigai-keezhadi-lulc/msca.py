"""
Multi-scale cross-attention transformer (MSCA) for LULC patch classification.

Flow (matches the diagram):
  1) multi-scale patch partition + embedding   (one patch size per scale)
  2) per-scale transformer encoder             (self-attention within a scale)
  3) cross-scale attention                     (Q from scale i, K/V from the other scales)
  4) multi-scale feature fusion                (pool each scale -> concat -> MLP)
The fused vector is classified into the centre-pixel land cover class.
"""
import torch
import torch.nn as nn


class ScaleEmbed(nn.Module):
    """Patch partition + linear projection + learnable positional encoding for one scale."""

    def __init__(self, n_bands, img_size, patch, dim):
        super().__init__()
        assert img_size % patch == 0, f"img_size {img_size} must be divisible by patch size {patch}"
        self.proj = nn.Conv2d(n_bands, dim, kernel_size=patch, stride=patch)  # = linear projection of each patch
        self.pos = nn.Parameter(torch.zeros(1, (img_size // patch) ** 2, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2) + self.pos  # (B, N, D)


class ScaleEncoder(nn.Module):
    """Self-attention transformer encoder inside one scale."""

    def __init__(self, dim, depth, heads, mlp_ratio, dropout):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(self.encoder(x))


class CrossScaleBlock(nn.Module):
    """For each scale i: queries come from scale i, keys/values from the tokens of all other scales."""

    def __init__(self, n_scales, dim, heads, mlp_ratio, dropout):
        super().__init__()
        self.n = n_scales
        hidden = int(dim * mlp_ratio)
        self.norm_q = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_scales)])
        self.norm_kv = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_scales)])
        self.attn = nn.ModuleList([
            nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True) for _ in range(n_scales)])
        self.norm_ff = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_scales)])
        self.ff = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(hidden, dim), nn.Dropout(dropout)) for _ in range(n_scales)])

    def forward(self, toks):
        normed = [self.norm_kv[j](t) for j, t in enumerate(toks)]
        out = []
        for i, t in enumerate(toks):
            kv = torch.cat([normed[j] for j in range(self.n) if j != i], dim=1)
            a, _ = self.attn[i](self.norm_q[i](t), kv, kv, need_weights=False)
            t = t + a
            t = t + self.ff[i](self.norm_ff[i](t))
            out.append(t)
        return out


class MultiScaleCrossAttnNet(nn.Module):
    def __init__(self, n_bands, n_classes, img_size=32, patch_sizes=(4, 8, 16), dim=128,
                 depth=2, cross_depth=2, heads=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        patch_sizes = tuple(patch_sizes)
        self.embeds = nn.ModuleList([ScaleEmbed(n_bands, img_size, p, dim) for p in patch_sizes])
        self.encoders = nn.ModuleList([ScaleEncoder(dim, depth, heads, mlp_ratio, dropout) for _ in patch_sizes])
        self.cross = nn.ModuleList([
            CrossScaleBlock(len(patch_sizes), dim, heads, mlp_ratio, dropout) for _ in range(cross_depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in patch_sizes])
        self.head = nn.Sequential(          # fusion: concat + MLP
            nn.Linear(dim * len(patch_sizes), dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, n_classes))

    def forward(self, x):
        toks = [enc(emb(x)) for emb, enc in zip(self.embeds, self.encoders)]   # per-scale self-attention
        for blk in self.cross:                                                 # cross-scale attention
            toks = blk(toks)
        feats = [norm(t).mean(dim=1) for norm, t in zip(self.norms, toks)]     # pool each scale
        return self.head(torch.cat(feats, dim=-1))                             # fusion -> logits


def build_msca(**cfg):
    return MultiScaleCrossAttnNet(**cfg)
