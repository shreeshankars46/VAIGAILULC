"""Keep 2024 rows; drop val points whose 32x32 window could overlap a training window.
Reads data/samples/{train,val}_samples.csv, writes data/samples/{train,val}_2024.csv"""
import pandas as pd
from scipy.spatial import cKDTree

BUFFER_DEG = 0.0032   # ~350 m: a 32 px window at 10 m is 320 m wide

tr = pd.read_csv("data/samples/train_samples.csv")
va = pd.read_csv("data/samples/val_samples.csv")
tr, va = tr[tr["year"] == 2024], va[va["year"] == 2024]
d, _ = cKDTree(tr[["lon", "lat"]].values).query(va[["lon", "lat"]].values)
dropped = int((d < BUFFER_DEG).sum())
va = va[d >= BUFFER_DEG]
tr.to_csv("data/samples/train_2024.csv", index=False)
va.to_csv("data/samples/val_2024.csv", index=False)
print(f"dropped {dropped} val points too close to training points")
for n, x in (("train", tr), ("val", va)):
    print(n, len(x), x["class_id"].value_counts().sort_index().to_dict())
