"""Deep-learning baselines vs MSCA: trains patch-CNN, plain ViT (patch 4 and 8), CrossViT and MSCA on the SAME cached patches, the SAME
spatial validation points and the SAME seeds, then tabulates agreement (OA), kappa, macro-F1, parameters and training time.

  python dl_baselines.py --train_cache data/cache_2025/train_patches.npz --val_cache data/cache_2025/val_patches.npz ^
      --epochs 30 --seeds 0 1 2 --out_dir outputs/dl_baselines_2025
Re-running skips finished runs.  --only CNN VIT4 ... runs a subset.  --dry_print lists commands only.
Writes: dl_runs.csv, dl_summary.csv, dl_perclass_f1.csv, fig_dl_baselines.png
Maps from any checkpoint:  python predict_msca.py --checkpoint checkpoints/dl/CNN_s0.pt --raster <stack.tif> --out <map.tif>
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

from ablation_classifier import CLASSES, metrics

# name -> (label, arch, extra train options)
VARIANTS = {
    "CNN":      ("Patch CNN (ResNet-style)",    "cnn",      []),
    "VIT4":     ("Plain ViT, patch 4",          "vit",      ["--patch_sizes", "4"]),
    "VIT8":     ("Plain ViT, patch 8",          "vit",      ["--patch_sizes", "8"]),
    "CROSSVIT": ("CrossViT (patch 4 + 8)",      "crossvit", ["--patch_sizes", "4", "8"]),
    "MSCA":     ("MSCA (proposed)",             "msca",     ["--patch_sizes", "4", "8", "16", "--cross_depth", "2"]),
}
COL = {"CNN": "#9AA5B1", "VIT4": "#C9A66B", "VIT8": "#C9A66B", "CROSSVIT": "#5B8DB8", "MSCA": "#1F4E79"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_cache", default="data/cache_2025/train_patches.npz")
    ap.add_argument("--val_cache", default="data/cache_2025/val_patches.npz")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--only", nargs="+", default=None, help=f"subset of {list(VARIANTS)}")
    ap.add_argument("--out_dir", default=os.path.join("outputs", "dl_baselines_2025"))
    ap.add_argument("--ckpt_dir", default=os.path.join("checkpoints", "dl"))
    ap.add_argument("--train_script", default="train_msca.py")
    ap.add_argument("--extra", default="", help="extra options for every run, e.g. \"--batch_size 128\"")
    ap.add_argument("--dry_print", action="store_true")
    a = ap.parse_args()
    names = a.only or list(VARIANTS)
    for n in names:
        if n not in VARIANTS:
            sys.exit(f"unknown variant {n}; choose from {list(VARIANTS)}")
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.ckpt_dir, exist_ok=True)

    runs = []
    for n in names:
        label, arch, extra = VARIANTS[n]
        for sd in a.seeds:
            ck = os.path.join(a.ckpt_dir, f"{n}_s{sd}.pt")
            conf, tfile = ck.replace(".pt", "_confusion.json"), ck.replace(".pt", "_time.txt")
            if not (os.path.exists(conf) and os.path.exists(ck)):
                cmd = [sys.executable, a.train_script, "--train_cache", a.train_cache, "--val_cache", a.val_cache,
                       "--epochs", str(a.epochs), "--seed", str(sd), "--arch", arch, "--out", ck] + extra + a.extra.split()
                print("==", n, "seed", sd, flush=True)
                if a.dry_print:
                    print(" ".join(cmd))
                else:
                    t0 = time.time()
                    subprocess.run(cmd, check=True)
                    open(tfile, "w").write(str(time.time() - t0))
            runs.append((n, sd, ck))
    if a.dry_print:
        return

    import torch
    rows, per_cls = [], {}
    for n, sd, ck in runs:
        cm = json.load(open(ck.replace(".pt", "_confusion.json")))["matrix"]
        oa, kp, mf, f1 = metrics(cm)
        npar = sum(v.numel() for v in torch.load(ck, map_location="cpu")["model_state"].values()
                   if v.dtype.is_floating_point) / 1e6
        tf = ck.replace(".pt", "_time.txt")
        mins = float(open(tf).read()) / 60 if os.path.exists(tf) else float("nan")
        rows.append(dict(variant=n, label=VARIANTS[n][0], seed=sd, oa=oa, kappa=kp, macro_f1=mf, params_M=npar, train_min=mins))
        per_cls.setdefault(n, []).append(f1)
    with open(os.path.join(a.out_dir, "dl_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ref = {r["seed"]: r for r in rows if r["variant"] == "MSCA"}
    sd_ = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    summ = []
    for n in names:
        rr = [r for r in rows if r["variant"] == n]
        oa, kp, mf = (np.array([r[k] for r in rr]) for k in ("oa", "kappa", "macro_f1"))
        d = [r["oa"] - ref[r["seed"]]["oa"] for r in rr if r["seed"] in ref]
        summ.append(dict(variant=n, label=VARIANTS[n][0], n_seeds=len(rr), oa_mean=oa.mean(), oa_sd=sd_(oa),
                         kappa_mean=kp.mean(), kappa_sd=sd_(kp), f1_mean=mf.mean(), f1_sd=sd_(mf),
                         d_oa_vs_msca=np.mean(d) if d else float("nan"), d_oa_sd=sd_(d) if d else float("nan"),
                         params_M=rr[0]["params_M"], train_min=np.nanmean([r["train_min"] for r in rr])))
    with open(os.path.join(a.out_dir, "dl_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in s.items()} for s in summ])
    with open(os.path.join(a.out_dir, "dl_perclass_f1.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant"] + CLASSES)
        for n in names:
            w.writerow([VARIANTS[n][0]] + [f"{v:.1f}" for v in np.mean(per_cls[n], 0)])

    print(f"\n{'model':<28}{'OA %':>14}{'kappa':>15}{'macro-F1 %':>15}{'dOA vs MSCA':>14}{'params M':>10}{'min/run':>9}")
    for s in summ:
        print(f"{s['label']:<28}{s['oa_mean']:8.2f}+-{s['oa_sd']:4.2f}{s['kappa_mean']:9.3f}+-{s['kappa_sd']:5.3f}"
              f"{s['f1_mean']:9.2f}+-{s['f1_sd']:4.2f}{s['d_oa_vs_msca']:+10.2f}{s['params_M']:10.2f}{s['train_min']:9.1f}")
    print(f"\n(validation points are Dynamic World labels at held-out locations: agreement with DW, mean +- sd over {len(a.seeds)} seeds;"
          " a difference below about 2 sd is not distinguishable from seed noise)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (k, t) in zip(axs, [("oa", "Overall accuracy (%)"), ("kappa", "Cohen's kappa"), ("f1", "Macro F1 (%)")]):
        m = np.array([s[k + "_mean"] for s in summ])
        e = np.array([s[k + "_sd"] for s in summ])
        ax.barh(range(len(summ)), m, xerr=e, color=[COL[s["variant"]] for s in summ], edgecolor="k", lw=0.5, capsize=3)
        ax.set_yticks(range(len(summ)))
        ax.set_yticklabels([s["label"] for s in summ] if k == "oa" else [""] * len(summ), fontsize=9)
        ax.invert_yaxis()
        lo, hi = (m - e).min(), (m + e).max()
        pad = (hi - lo) * 0.3 + 1e-6
        ax.set_xlim(lo - pad, hi + pad)
        for i, (v, s_) in enumerate(zip(m, e)):
            ax.text(v + s_, i, f" {v:.3f}" if k == "kappa" else f" {v:.1f}", va="center", fontsize=8)
        ax.set_title(t, fontweight="bold")
        ax.grid(axis="x", color="#ddd", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_dl_baselines.png"), dpi=300)
    print("saved", os.path.join(a.out_dir, "fig_dl_baselines.png"))


if __name__ == "__main__":
    main()
