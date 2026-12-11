"""
Full-scene map from a trained MSCA-F checkpoint.  Same sliding-window scheme as predict_msca.py (each prediction fills a stride x stride
block), but every window also gets its two context windows from the pyramid rasters (make_pyramid.py).

  python predict_msca_f.py --checkpoint checkpoints\\mscaf\\mscaf.pt --raster data\\rasters28\\vaigai_2025.tif ^
      --pyr_dir data\\rasters28\\pyramid --stride 8 --out outputs\\map_mscaf_2025.tif
"""
import argparse
import os

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from tqdm import tqdm

from msca_f import build_mscaf
from utils_geo import read_rows_padded

P = 32
FACTORS = (1, 2, 4)


def windows(strip, centres, f, device):
    """strip: (C, P, W_f) rows already centred on the target row; returns (n, C, P, P) windows centred on centres // f (edge-clamped)."""
    c0 = torch.as_tensor(centres // f - P // 2, device=device)
    idx = (c0[:, None] + torch.arange(P, device=device)[None]).clamp_(0, strip.shape[2] - 1)
    return strip[:, :, idx].permute(2, 0, 1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--raster", required=True)
    ap.add_argument("--pyr_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--no_amp", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not a.no_amp

    ck = torch.load(a.checkpoint, map_location="cpu")
    assert ck.get("arch") == "mscaf", "not an MSCA-F checkpoint"
    model = build_mscaf(**ck["cfg"])
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    sel = ck.get("bands")
    mean = torch.tensor(ck["band_stats"]["mean"], dtype=torch.float32, device=device).view(1, 1, -1, 1, 1)
    std = torch.tensor(ck["band_stats"]["std"], dtype=torch.float32, device=device).view(1, 1, -1, 1, 1)
    base = os.path.splitext(os.path.basename(a.raster))[0]
    paths = [a.raster] + [os.path.join(a.pyr_dir, f"{base}_p{f}.tif") for f in FACTORS[1:]]
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} (run make_pyramid.py)")
    srcs = [rasterio.open(p) for p in paths]
    s0 = srcs[0]
    H, W, stride = s0.height, s0.width, a.stride
    if s0.count != ck["raster_bands"]:
        raise ValueError(f"raster has {s0.count} bands, the model was trained on {ck['raster_bands']}")
    prof = s0.profile.copy()
    prof.update(count=1, dtype="uint8", nodata=255, compress="lzw", tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
    n_rows, n_cols = -(-H // stride), -(-W // stride)
    cc_all = np.minimum(np.arange(n_cols) * stride + stride // 2, W - 1)
    print(f"{H} x {W}; {n_rows} x {n_cols} blocks (stride {stride}); scales used {ck['cfg']['scales']}")
    with rasterio.open(a.out, "w", **prof) as dst:
        for i in tqdm(range(n_rows), desc="Rows"):
            r0, r1 = i * stride, min(H, (i + 1) * stride)
            rc = min(i * stride + stride // 2, H - 1)
            strips = [torch.from_numpy(read_rows_padded(s, rc // f - P // 2, P)).to(device) for s, f in zip(srcs, FACTORS)]
            valid = torch.nonzero((strips[0][:, P // 2, torch.as_tensor(cc_all, device=device)] != 0).any(0)).flatten().cpu().numpy()
            row = np.full(n_cols, 255, dtype=np.uint8)
            for b in range(0, len(valid), a.batch_size):
                sub = valid[b:b + a.batch_size]
                cc = cc_all[sub]
                x = torch.stack([windows(st, cc, f, device) for st, f in zip(strips, FACTORS)], 1)   # (n, 3, C, P, P)
                if sel is not None:
                    x = x[:, :, sel]
                x = (x - mean) / std
                with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    row[sub] = model(x).argmax(1).cpu().numpy().astype(np.uint8)
            dst.write(np.tile(np.repeat(row, stride)[:W], (r1 - r0, 1)), 1, window=Window(0, r0, W, r1 - r0))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
