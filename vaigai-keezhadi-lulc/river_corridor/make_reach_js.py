"""Builds the ready-to-paste Earth Engine script for the channel-width time series from your river line.
  python make_reach_js.py --river data\\vaigai_river.geojson --template channel_width_template.js --out channel_width_landsat.js --reach_km 5
It cuts the river line into reaches of about --reach_km, thins the vertices to one every ~--spacing_m, writes them into the script as the variable 'reaches',
and prints how many reaches and the total length.  Optional: --bbox west south east north keeps only the part of the river inside the box.
"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--river", required=True); ap.add_argument("--template", default="channel_width_template.js"); ap.add_argument("--out", default="channel_width_landsat.js")
ap.add_argument("--reach_km", type=float, default=5.0); ap.add_argument("--spacing_m", type=float, default=100.0)
ap.add_argument("--bbox", type=float, nargs=4, default=None)
ap.add_argument("--list", action="store_true", help="only list the features of the file (longest first) with their properties, then stop")
ap.add_argument("--name", default=None, help="keep only features whose text properties contain this word (e.g. Vaigai)")
ap.add_argument("--min_feature_km", type=float, default=0.0, help="drop features shorter than this (tributary stubs)")
ap.add_argument("--max_reaches", type=int, default=120)
A = ap.parse_args()
gj = json.load(open(A.river, encoding="utf-8"))
feats = gj["features"] if "features" in gj else [{"type": "Feature", "properties": {}, "geometry": gj.get("geometry", gj)}]
def hav(a, b):
    la1, la2 = np.radians(a[1]), np.radians(b[1]); dlon = np.radians(b[0] - a[0]); dlat = la2 - la1
    h = np.sin(dlat / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2) ** 2
    return 6371000 * 2 * np.arcsin(np.sqrt(h))
def flen(g):
    ls = [g["coordinates"]] if g["type"] == "LineString" else (g["coordinates"] if g["type"] == "MultiLineString" else [])
    return sum(hav(a, b) for l in ls for a, b in zip(l[:-1], l[1:])) / 1000.0
info = sorted(((flen(f["geometry"]), f.get("properties") or {}, f) for f in feats if f.get("geometry")), key=lambda t: -t[0])
if A.list:
    print(f"{len(info)} features, {sum(i[0] for i in info):.0f} km in total; longest first:")
    for km, pr, _ in info[:25]:
        print(f"{km:8.1f} km  {dict(list(pr.items())[:6])}")
    raise SystemExit(0)
if A.name:
    info = [i for i in info if any(isinstance(v, str) and A.name.lower() in v.lower() for v in i[1].values())]
    print(f"{len(info)} features match '{A.name}', {sum(i[0] for i in info):.0f} km")
info = [i for i in info if i[0] >= A.min_feature_km]
lines = []
for _, _, f in info:
    g = f["geometry"]
    if g["type"] == "LineString": lines.append(g["coordinates"])
    elif g["type"] == "MultiLineString": lines.extend(g["coordinates"])
reaches, total = [], 0.0
for ln in lines:
    pts = [(p[0], p[1]) for p in ln]
    if A.bbox:
        w, s, e, n = A.bbox; pts = [p for p in pts if w <= p[0] <= e and s <= p[1] <= n]
    if len(pts) < 2: continue
    thin = [pts[0]]
    for p in pts[1:]:
        if hav(thin[-1], p) >= A.spacing_m: thin.append(p)
    if thin[-1] != pts[-1]: thin.append(pts[-1])
    cur, acc = [thin[0]], 0.0
    for a, b in zip(thin[:-1], thin[1:]):
        acc += hav(a, b); cur.append(b)
        if acc >= A.reach_km * 1000:
            reaches.append(cur); total += acc; cur, acc = [b], 0.0
    if len(cur) > 1 and acc > 0.4 * A.reach_km * 1000: reaches.append(cur); total += acc
    elif len(cur) > 1 and reaches: reaches[-1].extend(cur[1:]); total += acc
js = "var reaches = ee.FeatureCollection([\n" + ",\n".join(f"  ee.Feature(ee.Geometry.LineString({[[round(x, 5), round(y, 5)] for x, y in r]}), {{reach: {i + 1}}})" for i, r in enumerate(reaches)) + "\n]);\n"
src = open(A.template, encoding="utf-8").read()
if "//__REACHES__" not in src: raise SystemExit("template has no //__REACHES__ marker")
open(A.out, "w", encoding="utf-8").write(src.replace("//__REACHES__", js))
if len(reaches) > A.max_reaches: print(f"WARNING: {len(reaches)} reaches is a lot for Earth Engine; restrict with --name, --bbox or --min_feature_km, or raise --reach_km")
print(f"{len(reaches)} reaches, {total / 1000:.0f} km, script size {len(js) / 1000:.0f} kB -> {A.out}")
