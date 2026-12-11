"""Writes data\\vaigai_mainstem.geojson: only the features whose properties name the Vaigai (same filter as make_reach_js.py --name vaigai), so that
canals and small streams do not distort the height-above-drainage (HAND) flood zone.   python make_mainstem.py --river data\\vaigai_river.geojson --name vaigai --out data\\vaigai_mainstem.geojson"""
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument("--river", required=True); ap.add_argument("--name", default="vaigai"); ap.add_argument("--out", default="vaigai_mainstem.geojson")
A = ap.parse_args(); gj = json.load(open(A.river, encoding="utf-8"))
keep = [f for f in gj["features"] if f.get("geometry") and any(isinstance(v, str) and A.name.lower() in v.lower() for v in (f.get("properties") or {}).values())]
json.dump({"type": "FeatureCollection", "features": keep}, open(A.out, "w")); print(len(keep), "features ->", A.out)
