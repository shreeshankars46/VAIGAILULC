"""
Deep-learning baselines for the same 32x32 x 28-band window -> centre-pixel class task as MSCA.

  cnn      PatchCNN   residual CNN (3 stages, BatchNorm, global pooling) - the standard convolutional patch classifier
  vit      PlainViT   single-scale ViT (Dosovitskiy et al.): one patch size, [CLS] token, learnable positions
  crossvit CrossViT   dual-branch ViT (Chen et al., ICCV 2021): fine + coarse patch branches, fused by
                      [CLS]-token cross-attention (each branch's CLS attends to the other branch's patch tokens)

All take (B, C, 32, 32) and return (B, n_classes), so they train/predict through the same pipeline as MSCA.
build_model(arch, **cfg) is the single entry point (arch "msca" is forwarded to msca.build_msca).
"""
import torch
import torch.nn as nn

from msca import build_msca


# ---------------------------------------------------------------- CNN
class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.act = nn.GELU()
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.b2(self.c2(self.act(self.b1(self.c1(x)))))
        return self.act(y + (x if self.skip is None else self.skip(x)))


class PatchCNN(nn.Module):
    def __init__(self, n_bands, n_classes, img_size=32, widths=(64, 128, 256), blocks=2, dropout=0.1, **_):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(n_bands, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.GELU())
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            for b in range(blocks):
                layers.append(ResBlock(cin, w, 2 if (b == 0 and i > 0) else 1))
                cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cin, n_classes))

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean(dim=(2, 3)))


# ---------------------------------------------------------------- shared transformer pieces
def encoder(dim, depth, heads, mlp_ratio, dropout):
    layer = nn.TransformerEncoderLayer(dim, heads, int(dim * mlp_ratio), dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class Embed(nn.Module):
    """Patch embedding + [CLS] + positions."""

    def __init__(self, n_bands, img_size, patch, dim):
        super().__init__()
        assert img_size % patch == 0
        self.proj = nn.Conv2d(n_bands, dim, patch, patch)
        n = (img_size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        t = self.proj(x).flatten(2).transpose(1, 2)
        return torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos


# ---------------------------------------------------------------- plain ViT
class PlainViT(nn.Module):
    def __init__(self, n_bands, n_classes, img_size=32, patch_sizes=(4,), dim=192, depth=6, heads=6,
                 mlp_ratio=4.0, dropout=0.1, **_):
        super().__init__()
        self.embed = Embed(n_bands, img_size, patch_sizes[0], dim)
        self.enc = encoder(dim, depth, heads, mlp_ratio, dropout)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.head(self.norm(self.enc(self.embed(x)))[:, 0])


# ---------------------------------------------------------------- CrossViT
class CLSCross(nn.Module):
    """CLS token of branch A (projected to B's width) attends to [itself ; patch tokens of B]; then projected back."""

    def __init__(self, dim_a, dim_b, heads, dropout):
        super().__init__()
        self.pa, self.pb = nn.Linear(dim_a, dim_b), nn.Linear(dim_b, dim_a)
        self.ln = nn.LayerNorm(dim_b)
        self.attn = nn.MultiheadAttention(dim_b, heads, dropout=dropout, batch_first=True)

    def forward(self, cls_a, tok_b):
        q = self.pa(cls_a)
        kv = self.ln(torch.cat([q, tok_b], 1))
        a, _ = self.attn(self.ln(q), kv, kv, need_weights=False)
        return cls_a + self.pb(q + a)


class CrossViT(nn.Module):
    def __init__(self, n_bands, n_classes, img_size=32, patch_sizes=(4, 8), dims=(96, 128), depths=(2, 2),
                 n_blocks=4, cross_depth=1, heads=4, mlp_ratio=4.0, dropout=0.1, **_):
        super().__init__()
        ps = tuple(patch_sizes)[:2]
        self.emb = nn.ModuleList([Embed(n_bands, img_size, p, d) for p, d in zip(ps, dims)])
        # multi-scale transformer encoder = n_blocks x (per-branch encoders -> cross-attention fusion)
        self.enc = nn.ModuleList([nn.ModuleList([encoder(d, dp, heads, mlp_ratio, dropout) for d, dp in zip(dims, depths)])
                                  for _ in range(n_blocks)])
        self.x_ab = nn.ModuleList([nn.ModuleList([CLSCross(dims[0], dims[1], heads, dropout) for _ in range(cross_depth)])
                                   for _ in range(n_blocks)])
        self.x_ba = nn.ModuleList([nn.ModuleList([CLSCross(dims[1], dims[0], heads, dropout) for _ in range(cross_depth)])
                                   for _ in range(n_blocks)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        self.heads = nn.ModuleList([nn.Linear(d, n_classes) for d in dims])

    def forward(self, x):
        a, b = (e(x) for e in self.emb)
        for enc, xab, xba in zip(self.enc, self.x_ab, self.x_ba):
            a, b = enc[0](a), enc[1](b)
            for ca, cb in zip(xab, xba):
                ca_new = ca(a[:, :1], b[:, 1:])        # CLS_a attends to patch tokens of b
                cb_new = cb(b[:, :1], a[:, 1:])        # CLS_b attends to patch tokens of a
                a = torch.cat([ca_new, a[:, 1:]], 1)
                b = torch.cat([cb_new, b[:, 1:]], 1)
        return sum(h(n(t)[:, 0]) for h, n, t in zip(self.heads, self.norms, (a, b))) / 2   # average the two CLS heads


ARCHS = {"cnn": PatchCNN, "vit": PlainViT, "crossvit": CrossViT}


def build_model(arch, **cfg):
    if arch == "msca":
        return build_msca(**cfg)
    return ARCHS[arch](**cfg)


if __name__ == "__main__":      # parameter-count / shape check
    x = torch.randn(4, 28, 32, 32)
    for a, c in [("cnn", {}), ("vit", {}), ("crossvit", {}),
                 ("msca", dict(patch_sizes=[4, 8, 16], dim=128, depth=2, cross_depth=2, heads=4))]:
        m = build_model(a, n_bands=28, n_classes=7, img_size=32, **c)
        print(f"{a:9s} out {tuple(m(x).shape)}  params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M")
