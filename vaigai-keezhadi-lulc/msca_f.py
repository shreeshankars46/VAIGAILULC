"""
MSCA-F: multi-scale cross-attention over a context PYRAMID (field-of-view scales), for centre-pixel land-cover classification.

Why it differs from msca.py: in msca.py all three scales are re-tokenisations of the SAME 32x32 pixels, so the coarse scales add no new
information.  Here the input is (B, S, C, 32, 32): scale 0 = the 32x32 window at 10 m, scale 1 = 640 m around the pixel, scale 2 = 1.28 km
(both resampled to 32x32, see make_pyramid.py).  Each scale is tokenised with the same fine patch (default 4 -> 64 tokens), so the
coarse scales carry genuinely wider context.

  per-scale self-attention encoders (fine: `depth` layers, context: `ctx_depth`)
  cross-scale attention  (`cross`):
      "fine2ctx"  the FINE tokens query [own tokens ; context tokens] (context never replaces the fine detail; masking all context = fine only)
      "all"       every scale queries the tokens of all other scales (the msca.py pattern)
      "none"      no cross-attention; pooled scales are only concatenated (control)
  centre-aware readout (`readout`): "mean" | "centre" (mean of the 4 tokens around the window centre) | "attn" (learned-query attention pool + centre)
  regularisers: stochastic depth (`drop_path`), scale dropout (whole context scales hidden per sample, `scale_drop`),
                auxiliary fine-only head (`aux`): makes the fine path good by itself, so context can only add to it.
"""
import torch
import torch.nn as nn


def _drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = (torch.rand(x.size(0), 1, 1, device=x.device) >= p).to(x.dtype) / (1 - p)
    return x * keep


class MLP(nn.Module):
    def __init__(self, dim, ratio, dropout):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(dim, int(dim * ratio)), nn.GELU(), nn.Dropout(dropout),
                               nn.Linear(int(dim * ratio), dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.f(x)


class SelfBlock(nn.Module):
    def __init__(self, dim, heads, ratio, dropout, dp):
        super().__init__()
        self.n1, self.n2, self.dp = nn.LayerNorm(dim), nn.LayerNorm(dim), dp
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = MLP(dim, ratio, dropout)

    def forward(self, x):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + _drop_path(a, self.dp, self.training)
        return x + _drop_path(self.mlp(self.n2(x)), self.dp, self.training)


class CrossBlock(nn.Module):
    """Queries q attend over kv (optionally with a key padding mask: True = ignore)."""

    def __init__(self, dim, heads, ratio, dropout, dp):
        super().__init__()
        self.nq, self.nk, self.n2, self.dp = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim), dp
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = MLP(dim, ratio, dropout)

    def forward(self, q, kv, mask=None):
        a, _ = self.attn(self.nq(q), self.nk(kv), self.nk(kv), key_padding_mask=mask, need_weights=False)
        q = q + _drop_path(a, self.dp, self.training)
        return q + _drop_path(self.mlp(self.n2(q)), self.dp, self.training)


class Embed(nn.Module):
    def __init__(self, n_bands, img, patch, dim):
        super().__init__()
        assert img % patch == 0
        self.proj = nn.Conv2d(n_bands, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, (img // patch) ** 2, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2) + self.pos


class Readout(nn.Module):
    def __init__(self, dim, heads, grid, mode):
        super().__init__()
        self.mode, self.grid = mode, grid
        self.out_dim = dim if mode in ("mean", "centre") else 2 * dim
        if mode == "attn":
            self.q = nn.Parameter(torch.zeros(1, 1, dim))
            nn.init.trunc_normal_(self.q, std=0.02)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.norm = nn.LayerNorm(dim)

    def centre(self, t):
        g = self.grid
        i = [(g // 2 - 1) * g + g // 2 - 1, (g // 2 - 1) * g + g // 2, (g // 2) * g + g // 2 - 1, (g // 2) * g + g // 2]
        return t[:, i].mean(1)

    def forward(self, t):
        if self.mode == "mean":
            return t.mean(1)
        if self.mode == "centre":
            return self.centre(t)
        a, _ = self.attn(self.q.expand(len(t), -1, -1), self.norm(t), self.norm(t), need_weights=False)
        return torch.cat([a[:, 0], self.centre(t)], -1)


class MSCAF(nn.Module):
    def __init__(self, n_bands, n_classes, img_size=32, scales=(0, 1, 2), patch=4, dim=128, depth=2, ctx_depth=1,
                 cross_depth=2, heads=4, mlp_ratio=4.0, dropout=0.1, drop_path=0.1, cross="fine2ctx", readout="attn",
                 scale_drop=0.0, aux=False):
        super().__init__()
        assert cross in ("fine2ctx", "all", "none") and readout in ("mean", "centre", "attn") and scales[0] == 0
        self.scales, self.cross_mode, self.scale_drop, self.use_aux = list(scales), cross, scale_drop, bool(aux)
        n_ctx = len(scales) - 1
        if len(scales) == 1:
            cross = self.cross_mode = "none"
        grid = img_size // patch
        self.embed = nn.ModuleList([Embed(n_bands, img_size, patch, dim) for _ in scales])
        dps = [drop_path * k / max(1, depth - 1) for k in range(depth)]
        self.enc = nn.ModuleList([nn.Sequential(*[SelfBlock(dim, heads, mlp_ratio, dropout, dps[k]) for k in range(depth)])] +
                                 [nn.Sequential(*[SelfBlock(dim, heads, mlp_ratio, dropout, 0.0) for _ in range(ctx_depth)])
                                  for _ in range(n_ctx)])
        if cross == "fine2ctx":
            self.xblocks = nn.ModuleList([CrossBlock(dim, heads, mlp_ratio, dropout, drop_path) for _ in range(cross_depth)])
        elif cross == "all":
            self.xblocks = nn.ModuleList([nn.ModuleList([CrossBlock(dim, heads, mlp_ratio, dropout, drop_path) for _ in scales])
                                          for _ in range(cross_depth)])
        self.read = Readout(dim, heads, grid, readout)
        self.pool_ctx = cross != "fine2ctx"            # context scales are pooled into the feature unless they were folded into the fine tokens
        feat = self.read.out_dim + (dim * n_ctx if self.pool_ctx else 0)
        self.head = nn.Sequential(nn.LayerNorm(feat), nn.Linear(feat, dim * 2), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim * 2, n_classes))
        if self.use_aux:
            self.aux_read = Readout(dim, heads, grid, readout)
            self.aux_head = nn.Sequential(nn.LayerNorm(self.aux_read.out_dim), nn.Linear(self.aux_read.out_dim, n_classes))

    def forward(self, x, return_aux=False):
        toks = [enc(emb(x[:, s])) for s, emb, enc in zip(self.scales, self.embed, self.enc)]
        aux = self.aux_head(self.aux_read(toks[0])) if (self.use_aux and return_aux) else None
        if self.cross_mode == "fine2ctx":
            ctx = torch.cat(toks[1:], 1)
            kv_ok = torch.cat([toks[0], ctx], 1)
            mask = None
            if self.training and self.scale_drop > 0:
                B, n_fine, per = x.size(0), toks[0].size(1), toks[1].size(1)
                drop = torch.rand(B, len(toks) - 1, device=x.device) < self.scale_drop
                mask = torch.cat([torch.zeros(B, n_fine, dtype=torch.bool, device=x.device),
                                  drop.repeat_interleave(per, dim=1)], 1)
            fine = toks[0]
            for blk in self.xblocks:
                fine = blk(fine, torch.cat([fine, ctx], 1), mask)
            toks[0] = fine
        elif self.cross_mode == "all":
            for blks in self.xblocks:
                toks = [blk(t, torch.cat([o for j, o in enumerate(toks) if j != i], 1)) for i, (blk, t) in enumerate(zip(blks, toks))]
        feats = [self.read(toks[0])] + ([t.mean(1) for t in toks[1:]] if self.pool_ctx else [])
        out = self.head(torch.cat(feats, -1))
        return (out, aux) if return_aux else out


def build_mscaf(**cfg):
    return MSCAF(**cfg)


if __name__ == "__main__":
    x = torch.randn(4, 3, 28, 32, 32)
    for name, c in [("fine only", dict(scales=[0], cross="none", readout="mean")),
                    ("fine only + attn readout", dict(scales=[0], cross="none")),
                    ("ctx, no cross", dict(cross="none")), ("ctx, fine2ctx (proposed)", dict(cross="fine2ctx", scale_drop=0.3, aux=True)),
                    ("ctx, all-to-all", dict(cross="all"))]:
        m = MSCAF(28, 7, **c)
        o = m(x, return_aux=True)
        print(f"{name:28s} params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M  out {tuple(o[0].shape)}")
