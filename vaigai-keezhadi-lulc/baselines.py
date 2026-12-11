"""RF and SVM on the SAME cached points as the transformer, scored side by side.
Pixel-based features = the 28 band values of the centre pixel (the standard RF/SVM setup).
Usage:
  python baselines.py --train_cache data/cache28/train_patches.npz --val_cache data/cache28/val_patches.npz --checkpoint checkpoints/msca28_2024.pt
"""
import argparse
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from msca import build_msca


def centre(X):
    c = X.shape[-1] // 2
    return X[:, :, c, c]


def per_class_recall(y, p):
    cm = confusion_matrix(y, p, labels=list(range(config.N_CLASSES)))
    return cm.diagonal() / cm.sum(1).clip(1)


def msca_predict(ckpt_path, X):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = build_msca(**ckpt["cfg"])
    model.load_state_dict(ckpt["model_state"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    sel = ckpt.get("bands")
    if sel is not None:
        X = X[:, sel]
    m = torch.tensor(ckpt["band_stats"]["mean"]).view(1, -1, 1, 1)
    s = torch.tensor(ckpt["band_stats"]["std"]).view(1, -1, 1, 1)
    X = (torch.from_numpy(X).float() - m) / s
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), 256):
            out.append(model(X[i:i + 256].to(dev)).argmax(1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_cache", required=True)
    ap.add_argument("--val_cache", required=True)
    ap.add_argument("--checkpoint", default=None, help="optional MSCA checkpoint to score on the same points")
    ap.add_argument("--bands", type=int, nargs="+", default=None, help="1-based bands for RF/SVM (default all)")
    a = ap.parse_args()

    tr, va = np.load(a.train_cache), np.load(a.val_cache)
    Xtr, ytr, Xva, yva = tr["X"], tr["y"], va["X"], va["y"]
    sel = [b - 1 for b in a.bands] if a.bands else None
    Ftr = centre(Xtr[:, sel] if sel else Xtr).astype(np.float64)
    Fva = centre(Xva[:, sel] if sel else Xva).astype(np.float64)

    preds = {}
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0).fit(Ftr, ytr)
    preds["RF"] = rf.predict(Fva)
    sc = StandardScaler().fit(Ftr)
    svm = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(Ftr), ytr)
    preds["SVM"] = svm.predict(sc.transform(Fva))
    if a.checkpoint:
        preds["MSCA"] = msca_predict(a.checkpoint, Xva)

    names = list(preds)
    print(f"\nScored on {len(yva)} val points (labels = Dynamic World, NOT ground truth)\n")
    print(f"{'Class':20s}" + "".join(f"{n:>8s}" for n in names))
    recs = {n: per_class_recall(yva, p) for n, p in preds.items()}
    for i, c in enumerate(config.CLASS_NAMES):
        print(f"{c:20s}" + "".join(f"{recs[n][i] * 100:7.1f}%" for n in names))
    print("-" * (20 + 8 * len(names)))
    for label, fn in (("Overall acc", lambda p: (p == yva).mean() * 100),
                      ("Macro F1", lambda p: f1_score(yva, p, average="macro") * 100),
                      ("Kappa x100", lambda p: cohen_kappa_score(yva, p) * 100)):
        print(f"{label:20s}" + "".join(f"{fn(preds[n]):7.1f}%" if label != "Kappa x100" else f"{fn(preds[n]):8.1f}" for n in names))


if __name__ == "__main__":
    main()
