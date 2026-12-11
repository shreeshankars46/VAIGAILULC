"""
MSCA-R: the original multi-scale cross-attention architecture (the paper figure), made trainable on small labelled sets.

UNCHANGED from msca.py (same figure): one 32x32 x 28-band window -> three patch partitions (4, 8, 16) -> token embedding ->
per-scale self-attention encoder -> cross-scale attention (queries of scale i attend to the tokens of the other two scales) ->
per-scale pooling -> concatenation -> classification head.

What changes (training-side fixes, the same ones that made MSCA-F work; the diagram only needs two small additions):
  * dim 64 (not 128) and 1 self-attention layer per scale, 1 cross-scale block   -> far fewer parameters for ~1-2k labelled pixels
  * stochastic depth (drop_path) in every block
  * centre-aware readout: each scale pools [learned-query attention pool ; mean of the 2x2 tokens around the window centre]
    (the label belongs to the CENTRE pixel; a plain mean over all tokens dilutes it with the neighbours)
  * deep supervision: a small auxiliary head on every scale's pooled feature (training only) so each scale must be useful on its own
`cross_depth=0` gives the no-cross-attention control, `readout="mean"` the original pooling.
"""
import torch
import torch.nn as nn
from msca import ScaleEmbed, CrossScaleBlock


def _dp(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = (torch.rand(x.size(0), 1, 1, device=x.device) >= p).to(x.dtype) / (1 - p)
    return x * keep


class SelfBlock(nn.Module):
    def __init__(self, dim, heads, ratio, dropout, dp):
        super().__init__()
        self.n1, self.n2, self.dp = nn.LayerNorm(dim), nn.LayerNorm(dim), dp
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * ratio)), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(int(dim * ratio), dim), nn.Dropout(dropout))

    def forward(self, x):
        h = self.n1(x)
        x = x + _dp(self.attn(h, h, h, need_weights=False)[0], self.dp, self.training)
        return x + _dp(self.mlp(self.n2(x)), self.dp, self.training)


class Readout(nn.Module):
    """Learned-query attention pool + mean of the 2x2 tokens around the window centre (grid g x g)."""

    def __init__(self, dim, heads, grid, mode):
        super().__init__()
        self.mode, self.g = mode, grid
        self.norm = nn.LayerNorm(dim)
        if mode == "attn":
            self.q = nn.Parameter(torch.zeros(1, 1, dim))
            nn.init.trunc_normal_(self.q, std=0.02)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out_dim = dim * (2 if mode == "attn" else 1)

    def forward(self, t):
        t = self.norm(t)
        if self.mode == "mean":
            return t.mean(1)
        g = self.g
        grid = t.view(t.size(0), g, g, -1)
        c = g // 2
        centre = grid[:, max(c - 1, 0):c + 1, max(c - 1, 0):c + 1].mean((1, 2))
        pooled = self.attn(self.q.expand(t.size(0), -1, -1), t, t, need_weights=False)[0].squeeze(1)
        return torch.cat([pooled, centre], -1)


class MSCAR(nn.Module):
    def __init__(self, n_bands, n_classes, img_size=32, patch_sizes=(4, 8, 16), dim=64, depth=1, cross_depth=1,
                 heads=4, mlp_ratio=2.0, dropout=0.1, drop_path=0.1, readout="attn", aux=True):
        super().__init__()
        ps = [p for p in patch_sizes if p <= img_size]
        self.embeds = nn.ModuleList([ScaleEmbed(n_bands, img_size, p, dim) for p in ps])
        self.enc = nn.ModuleList([nn.Sequential(*[SelfBlock(dim, heads, mlp_ratio, dropout, drop_path) for _ in range(depth)])
                                  for _ in ps])
        self.cross = nn.ModuleList([CrossScaleBlock(len(ps), dim, heads, mlp_ratio, dropout) for _ in range(cross_depth)])
        self.reads = nn.ModuleList([Readout(dim, heads, img_size // p, readout) for p in ps])
        fd = self.reads[0].out_dim
        self.head = nn.Sequential(nn.Linear(fd * len(ps), dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, n_classes))
        self.use_aux = aux
        if aux:
            self.aux_heads = nn.ModuleList([nn.Linear(fd, n_classes) for _ in ps])

    def forward(self, x, return_aux=False):
        toks = [enc(emb(x)) for emb, enc in zip(self.embeds, self.enc)]
        for blk in self.cross:
            toks = blk(toks)
        feats = [r(t) for r, t in zip(self.reads, toks)]
        out = self.head(torch.cat(feats, -1))
        if not return_aux:
            return out
        aux = torch.stack([h(f) for h, f in zip(self.aux_heads, feats)]).mean(0) if self.use_aux else None
        return out, aux


def build_mscar(**cfg):
    return MSCAR(**cfg)
