"""Find good windows for local validation figures: scans the basin with 10 km windows (half-window steps), scores each one on the
2024 hindcast, and lists non-overlapping candidates of three kinds:
  SUCCESS      a lot of new built area and the prediction clearly beats 'no change'
  TYPICAL      moderate growth, a gain over 'no change' about like the basin average
  LIMITATION   a lot of observed change that the model misses (an honest failure case)
Each candidate comes with its bounding box and the ready-to-run commands.

  python pick_windows.py --pred outputs\\backtest\\2024_raw\\built_only\\lulc_msca_2024.tif --obs outputs\\map28_2024_s8.tif --prev outputs\\map_2023_s8.tif
Options: --win_km 10  --top 3  --min_valid 0.9  --exclude "77.8439 10.1308 77.9351 10.2221" (windows you already use, repeatable)
Writes outputs\\windows\\window_candidates.csv
"""
import argparse
import csv
import os

import numpy as np
import rasterio

import project_lulc as P
import validate_prediction as V

BUILT, NODATA = P.BUILT, P.NODATA


def sat(a):
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s


def box(s, r, c, h, w):
    return s[r + h, c + w] - s[r, c + w] - s[r + h, c] + s[r, c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--win_km", type=float, default=10.0)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--min_valid", type=float, default=0.9)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--exclude", action="append", default=[], help='"lon0 lat0 lon1 lat1" of windows already used')
    ap.add_argument("--out_dir", default=os.path.join("outputs", "windows"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with rasterio.open(a.pred) as s:
        pshape, tr, pred = s.shape, s.transform, s.read(1)
        px_km = P.pixel_km(s)
    obs = V.read_on_grid(a.obs, pshape, a.smooth)
    prev = V.read_on_grid(a.prev, pshape, a.smooth)
    valid = (pred != NODATA) & (obs != NODATA) & (prev != NODATA)
    n = int(round(a.win_km / px_km[0]))
    step = max(n // 2, 1)
    S = {k: sat(x.astype(np.float32)) for k, x in dict(
        valid=valid, prev_b=valid & (prev == BUILT), obs_b=valid & (obs == BUILT), pred_b=valid & (pred == BUILT),
        ag_pred=valid & (pred == obs), ag_prev=valid & (prev == obs)).items()}
    pix_km2 = px_km[0] * px_km[1]
    H, W = pshape
    rows = []
    for r in range(0, H - n, step):
        for c in range(0, W - n, step):
            v = box(S["valid"], r, c, n, n)
            if v < a.min_valid * n * n:
                continue
            nb = (box(S["obs_b"], r, c, n, n) - box(S["prev_b"], r, c, n, n)) * pix_km2
            npd = (box(S["pred_b"], r, c, n, n) - box(S["prev_b"], r, c, n, n)) * pix_km2
            ap_, an = 100 * box(S["ag_pred"], r, c, n, n) / v, 100 * box(S["ag_prev"], r, c, n, n) / v
            w, nrt = tr * (c, r)
            e, so = tr * (c + n, r + n)
            rows.append(dict(r=r, c=c, west=w, north=nrt, east=e, south=so, built_share=100 * box(S["prev_b"], r, c, n, n) / v,
                             new_built_obs=nb, new_built_pred=npd, agree_pred=ap_, agree_prev=an, gain=ap_ - an))
    if not rows:
        raise SystemExit("no valid windows (try a smaller --win_km)")
    ex = [tuple(map(float, e.split())) for e in a.exclude]

    def overlaps(x, y):
        ix = max(0, min(x["east"], y["east"]) - max(x["west"], y["west"]))
        iy = max(0, min(x["north"], y["north"]) - max(x["south"], y["south"]))
        return ix * iy > 0.2 * (x["east"] - x["west"]) * (x["north"] - x["south"])

    def blocked(x):
        return any(max(0, min(x["east"], e[2]) - max(x["west"], e[0])) * max(0, min(x["north"], e[3]) - max(x["south"], e[1])) > 0.2 *
                   (x["east"] - x["west"]) * (x["north"] - x["south"]) for e in ex)

    cand = [x for x in rows if not blocked(x)]
    med_gain = np.median([x["gain"] for x in cand])
    kinds = {
        "SUCCESS": sorted([x for x in cand if x["new_built_obs"] > 2 and x["gain"] > 0], key=lambda x: -(x["gain"] + 0.5 * x["new_built_obs"])),
        "TYPICAL": sorted([x for x in cand if x["new_built_obs"] > 1], key=lambda x: abs(x["gain"] - med_gain) - 0.2 * x["new_built_obs"]),
        "LIMITATION": sorted([x for x in cand if x["new_built_obs"] > 3], key=lambda x: (x["new_built_pred"] / x["new_built_obs"], -x["new_built_obs"])),
    }
    chosen, out = [], []
    for kind, lst in kinds.items():
        k = 0
        for x in lst:
            if any(overlaps(x, y) for y in chosen):
                continue
            chosen.append(x)
            out.append((kind, x))
            k += 1
            if k >= a.top:
                break
    with open(os.path.join(a.out_dir, "window_candidates.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "lon_min", "lat_min", "lon_max", "lat_max", "centre_lon", "centre_lat", "built_share_2023_pct",
                     "new_built_observed_km2", "new_built_predicted_km2", "agreement_pred_pct", "agreement_no_change_pct", "gain_points"])
        for kind, x in out:
            wr.writerow([kind, f"{x['west']:.4f}", f"{x['south']:.4f}", f"{x['east']:.4f}", f"{x['north']:.4f}",
                         f"{(x['west'] + x['east']) / 2:.4f}", f"{(x['south'] + x['north']) / 2:.4f}", f"{x['built_share']:.0f}",
                         f"{x['new_built_obs']:.1f}", f"{x['new_built_pred']:.1f}", f"{x['agree_pred']:.1f}", f"{x['agree_prev']:.1f}",
                         f"{x['gain']:+.1f}"])
    print(f"{len(rows)} windows scanned ({a.win_km:g} km); median gain over no-change {med_gain:+.1f} points\n")
    for i, (kind, x) in enumerate(out, 1):
        print(f"{i}. {kind:<10} bbox {x['west']:.4f} {x['south']:.4f} {x['east']:.4f} {x['north']:.4f}   "
              f"centre {(x['south'] + x['north']) / 2:.4f} N, {(x['west'] + x['east']) / 2:.4f} E")
        print(f"   built share {x['built_share']:.0f} %, new built observed {x['new_built_obs']:.1f} km2 / predicted {x['new_built_pred']:.1f} km2, "
              f"agreement {x['agree_pred']:.1f} % vs no-change {x['agree_prev']:.1f} % ({x['gain']:+.1f})")
    if out:
        k, x = out[0]
        b = f"{x['west']:.4f} {x['south']:.4f} {x['east']:.4f} {x['north']:.4f}"
        print(f"\nFor candidate 1: put [{x['west']:.4f}, {x['south']:.4f}, {x['east']:.4f}, {x['north']:.4f}] in the first line of gee_snapshot.js, then\n"
              f"  python grid_compare.py --image <your_png> --bbox {b} --grid_m 500 --pred {a.pred} --obs {a.obs} --prev {a.prev}")
    print(f"\nWrote {os.path.join(a.out_dir, 'window_candidates.csv')}")


if __name__ == "__main__":
    main()
