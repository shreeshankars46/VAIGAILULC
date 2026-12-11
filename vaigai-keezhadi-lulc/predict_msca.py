"""
Full-scene LULC map from a trained MSCA checkpoint (GPU, windowed reads, strip by strip).

Usage:
  python predict_msca.py --checkpoint checkpoints/msca_vaigai.pt \
      --raster data/rasters/vaigai_2024.tif --stride 8 --batch_size 1024 \
      --out outputs/lulc_msca_2024.tif
Each prediction fills a stride x stride block (stride 8 = 80 m at 10 m pixels).
"""
import argparse
import os

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from tqdm import tqdm

from dl_models import build_model
from utils_geo import read_rows_padded


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--raster", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Using device: {device} | bf16 autocast: {use_amp}")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    P, stride, half = ckpt["patch_size"], args.stride, ckpt["patch_size"] // 2
    model = build_model(ckpt.get("arch", "msca"), **ckpt["cfg"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    mean = torch.tensor(ckpt["band_stats"]["mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    std = torch.tensor(ckpt["band_stats"]["std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)

    with rasterio.open(args.raster) as src:
        H, W, C = src.height, src.width, src.count
        sel = ckpt.get("bands")
        expected = ckpt.get("raster_bands", ckpt["n_bands"])
        if C != expected:
            raise ValueError(f"Raster has {C} bands, model expects {expected}")
        profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=255, compress="lzw",
                       tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        n_rows, n_cols = -(-H // stride), -(-W // stride)
        print(f"Raster {H} x {W}; {n_rows} x {n_cols} = {n_rows * n_cols:,} blocks (stride {stride}); "
              f"outside-basin blocks are skipped")

        with rasterio.open(args.out, "w", **profile) as dst:
            for i in tqdm(range(n_rows), desc="Rows"):
                r_start, r_end = i * stride, min(H, (i + 1) * stride)
                rc = min(i * stride + stride // 2, H - 1)

                strip = read_rows_padded(src, rc - half, P)                                   # (C, P, W)
                strip = np.pad(strip, ((0, 0), (0, 0), (half, P - half + stride)), mode="edge")
                t = torch.from_numpy(strip).to(device)[:, :, stride // 2:]
                wins = t.unfold(2, P, stride)[:, :, :n_cols]                                  # (C, P, n_cols, P)

                valid = torch.nonzero((wins[:, half, :, half] != 0).any(0)).flatten()         # inside basin
                row_pred = np.full(n_cols, 255, dtype=np.uint8)
                for b in range(0, len(valid), args.batch_size):
                    idx = valid[b:b + args.batch_size]
                    batch = wins[:, :, idx, :].permute(2, 0, 1, 3).contiguous()               # (B, C, P, P)
                    if sel is not None:
                        batch = batch[:, sel]
                    batch = (batch - mean) / std
                    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        pred = model(batch).argmax(1)
                    row_pred[idx.cpu().numpy()] = pred.cpu().numpy().astype(np.uint8)

                block = np.repeat(row_pred, stride)[:W]
                dst.write(np.tile(block, (r_end - r_start, 1)), 1,
                          window=Window(0, r_start, W, r_end - r_start))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
