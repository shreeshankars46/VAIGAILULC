"""Score one or more maps against your hand-labelled reference points (independent of Dynamic World).

  python score_reference.py --labelled outputs\\reference\\reference_points_blind.csv --key outputs\\reference\\reference_points_key.csv ^
      --maps MSCA-F=outputs\\map_mscaf_2025.tif MSCA=outputs\\map28_2025_s8.tif DW=data\\dw_2025.tif --strata_map MSCA-F --ref_map MSCA
Per map: overall accuracy, kappa, macro-F1 (plain, over the labelled points), a 95% CI from a bootstrap, and the paired bootstrap difference
in accuracy vs --ref_map (same points, so the comparison is fair).  For --strata_map (the map the points were drawn from) it also gives the
area-weighted estimates of Olofsson et al. (2014): overall / user's / producer's accuracy with a 95% CI.
"""
import argparse
import os

import numpy as np
import pandas as pd
import rasterio

NAMES = ["Water", "Trees", "Flooded vegetation", "Crops", "Built area", "Bare ground", "Rangeland"]
ALIASES = {"water": 0, "water bodies": 0, "trees": 1, "tree": 1, "flooded vegetation": 2, "flooded veg": 2, "flooded veg.": 2, "crops": 3,
           "crop": 3, "built": 4, "built area": 4, "bare": 5, "bare ground": 5, "rangeland": 6, "grass": 6, "shrub": 6}


def parse(v):
    if pd.isna(v) or str(v).strip() == "":
        return -1
    t = str(v).strip().lower()
    try:                                   # "3", "3.0" (Excel / blanks turn the column into floats)
        k = float(t)
        return int(k) if k == int(k) and 0 <= k <= 6 else -1
    except ValueError:
        return ALIASES.get(t, -1)


def metrics(y, p):
    cm = np.zeros((7, 7))
    np.add.at(cm, (y, p), 1)
    n = cm.sum()
    oa = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    present = cm.sum(1) > 0
    return oa, (oa - pe) / (1 - pe), f1[present].mean(), cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelled", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--maps", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--strata_map", default=None)
    ap.add_argument("--ref_map", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "reference"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(a.labelled).merge(pd.read_csv(a.key), on="id")
    df["y"] = df["label"].map(parse)
    n0 = len(df)
    df = df[df["y"] >= 0].reset_index(drop=True)
    print(f"{len(df)} labelled points of {n0} ({n0 - len(df)} blank / unsure / unreadable)")
    maps = dict(m.split("=", 1) for m in a.maps)
    preds = {}
    for name, path in maps.items():
        with rasterio.open(path) as s:
            preds[name] = np.array([v[0] for v in s.sample(list(zip(df.lon, df.lat)))])
    ok = np.all([preds[n] <= 6 for n in maps], axis=0)
    df, preds = df[ok].reset_index(drop=True), {n: p[ok].astype(int) for n, p in preds.items()}
    y = df["y"].values.astype(int)
    print(f"{len(y)} points fall inside every map")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), (a.boot, len(y)))
    ref = a.ref_map or next(iter(maps))
    out = []
    for name in maps:
        p = preds[name]
        oa, kp, mf, cm = metrics(y, p)
        boots = (p[idx] == y[idx]).mean(1)
        d = (boots - (preds[ref][idx] == y[idx]).mean(1)) if name != ref else None
        out.append(dict(map=name, n=len(y), oa=oa * 100, oa_lo=np.percentile(boots, 2.5) * 100, oa_hi=np.percentile(boots, 97.5) * 100,
                        kappa=kp, macro_f1=mf * 100,
                        d_oa_vs_ref=(oa - (preds[ref] == y).mean()) * 100 if d is not None else 0.0,
                        d_lo=np.percentile(d, 2.5) * 100 if d is not None else 0.0, d_hi=np.percentile(d, 97.5) * 100 if d is not None else 0.0))
        pd.DataFrame(cm.astype(int), index=NAMES, columns=NAMES).to_csv(os.path.join(a.out_dir, f"reference_confusion_{name}.csv"))
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(a.out_dir, "reference_scores.csv"), index=False)
    print("\n" + res.round(2).to_string(index=False))
    print(f"\n(d_oa_vs_ref = accuracy difference vs {ref} with a paired-bootstrap 95% interval; if the interval contains 0 the maps are not distinguishable)")

    sm = a.strata_map or next(iter(maps))
    p = preds[sm]
    W = df["stratum_weight"].groupby(df["map_class"]).first()
    nh = df.groupby("map_class").size()
    cmw = np.zeros((7, 7))
    for h in W.index:
        sel = df["map_class"].values == h
        np.add.at(cmw, (p[sel], y[sel]), W[h] / nh[h])        # rows: map class, cols: reference class (proportions of area)
    oa = np.trace(cmw)
    ua = np.diag(cmw) / np.maximum(cmw.sum(1), 1e-12)
    pa = np.diag(cmw) / np.maximum(cmw.sum(0), 1e-12)
    var = sum(W[h] ** 2 * ua[h] * (1 - ua[h]) / max(nh[h] - 1, 1) for h in W.index)
    print(f"\nArea-weighted accuracy of '{sm}' (Olofsson et al. 2014): OA {oa * 100:.1f}% +- {1.96 * np.sqrt(var) * 100:.1f}% (95% CI)")
    pd.DataFrame({"class": NAMES, "users_acc_%": (ua * 100).round(1), "producers_acc_%": (pa * 100).round(1),
                  "mapped_share_%": (cmw.sum(1) * 100).round(2)}).to_csv(os.path.join(a.out_dir, f"reference_area_weighted_{sm}.csv"), index=False)


if __name__ == "__main__":
    main()
