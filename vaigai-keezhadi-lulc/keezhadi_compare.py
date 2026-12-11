"""Keezhadi site experiment: MSCA, MSCA-F, CNN, ViT, CrossViT, RF, SVM on independent hand-labelled polygons.

  python keezhadi_compare.py --cache data\\keezhadi\\kz_2025.npz --epochs 40 --seeds 0 1 2 --out_dir outputs\\keezhadi
  quick test:  --epochs 2 --seeds 0 --only RF SVM CNN MSCAF

Protocol (identical for every model)
 * folds come from kz_prepare.py: whole spatial blocks are held out;
 * training samples whose centre is closer than --purge pixels (default 16 = half a window) to a test sample are removed, so no labelled test
   pixel lies inside a training window at the fine scale (a purge of 32 would remove all window overlap but leaves only ~14% of the training
   data in a 3 km site; the 640 m / 1.28 km context windows overlap regardless, equally for every model);
 * NO model selection on the test fold: every network trains for a fixed number of epochs and the last epoch is evaluated;
 * class-weighted loss (inverse sqrt frequency) for every model, so rare classes count;
 * RF / SVM see the 28 band values of the centre pixel (the standard pixel-based setup);
 * all folds are pooled to one confusion matrix per seed; the uncertainty is a bootstrap over POLYGONS (not pixels), because pixels of one polygon
   are not independent.
Writes: summary.csv, perclass_f1.csv, perfold_macroF1.csv, paired_vs_<ref>.csv, confusion_<model>.csv, preds/*.npy, fig_keezhadi.png
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

REF = "MSCAF"


# ----------------------------------------------------------------------------- metrics
def metrics(cm):
    cm = np.asarray(cm, float)
    n = cm.sum()
    oa = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else 0.0
    tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    present = cm.sum(1) > 0
    return oa * 100, kappa, f1[present].mean() * 100, f1 * 100


def conf(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


# ----------------------------------------------------------------------------- models
def model_specs():
    """name -> (kind, label). kind: 'sk-rf', 'sk-svm', or ('dl', input 'fine'|'pyr', builder args)."""
    return {
        "RF":        ("rf", "Random forest (centre pixel)"),
        "SVM":       ("svm", "SVM-RBF (centre pixel)"),
        "CNN":       (("fine", "cnn", {}), "Patch CNN"),
        "VIT4":      (("fine", "vit", {"patch_sizes": [4]}), "Plain ViT (patch 4)"),
        "CROSSVIT":  (("fine", "crossvit", {"patch_sizes": [4, 8]}), "CrossViT"),
        "MSCA":      (("fine", "msca", dict(patch_sizes=[4, 8, 16], dim=128, depth=2, cross_depth=2, heads=4)),
                      "MSCA (original, 3 patch sizes)"),
        "MSCAR":     (("fine", "mscar", dict(patch_sizes=[4, 8, 16])), "MSCA-R (original architecture, regularised)"),
        "MSCAR_NOX": (("fine", "mscar", dict(patch_sizes=[4, 8, 16], cross_depth=0)), "MSCA-R without cross-scale attention"),
        "MSCAR_248": (("fine", "mscar", dict(patch_sizes=[2, 4, 8])), "MSCA-R, finer patches (2, 4, 8)"),
        "MSCAR_248_NOX": (("fine", "mscar", dict(patch_sizes=[2, 4, 8], cross_depth=0)), "MSCA-R finer patches, no cross-scale attention"),
        "MSCAR_MEAN": (("fine", "mscar", dict(patch_sizes=[4, 8, 16], readout="mean", aux=False)), "MSCA-R, mean pooling, no aux"),
        "MSCAF_FINE": (("pyr", "mscaf", dict(scales=[0], cross="none", readout="attn")), "MSCA-F, fine scale only"),
        "MSCAF_CX":  (("pyr", "mscaf", dict(scales=[0, 1, 2], cross="fine2ctx", readout="attn")), "MSCA-F, context + cross-attn"),
        "MSCAF":     (("pyr", "mscaf", dict(scales=[0, 1, 2], cross="fine2ctx", readout="attn", scale_drop=0.3, aux=True)),
                      "MSCA-F (full recipe)"),
    }


def build(kind, n_bands, K, img=32):
    import torch  # noqa
    _, arch, cfg = kind
    if arch == "mscar":
        from msca_r import build_mscar
        return build_mscar(n_bands=n_bands, n_classes=K, img_size=img, dropout=0.1, **cfg)
    if arch == "mscaf":
        from msca_f import build_mscaf
        return build_mscaf(n_bands=n_bands, n_classes=K, img_size=img, dropout=0.1, drop_path=0.1, **cfg)
    from dl_models import build_model
    cfg = dict(cfg)
    if "patch_sizes" in cfg:
        cfg["patch_sizes"] = [q for q in cfg["patch_sizes"] if q <= img]
    return build_model(arch, n_bands=n_bands, n_classes=K, img_size=img, dropout=0.1, **cfg)


def augment(x):
    import torch
    b = x.size(0)
    sh = (-1,) + (1,) * (x.dim() - 1)
    m = (torch.rand(b, device=x.device) < 0.5).view(sh)
    x = torch.where(m, x.flip(-1), x)
    m = (torch.rand(b, device=x.device) < 0.5).view(sh)
    x = torch.where(m, x.flip(-2), x)
    return torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), dims=(-2, -1))


def fit_dl(kind, Xtr, ytr, K, epochs, bs, seed, device, lr=3e-4, wd=0.05, warmup=2, ls=0.1):
    """Train one network (fixed epochs, last epoch kept). Xtr: int16 torch tensor (N, 3, C, 32, 32). -> pack for predict_dl."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    inp = kind[0]
    use_amp = device.type == "cuda"
    C = Xtr.shape[2]
    var, mean = torch.var_mean(Xtr[torch.randperm(len(Xtr))[:4000], 0].float(), dim=(0, 2, 3))
    std = var.sqrt().clamp_min(1e-6)
    mean, std = mean.view(1, 1, -1, 1, 1).to(device), std.view(1, 1, -1, 1, 1).to(device)
    pack = dict(inp=inp, mean=mean, std=std, device=device, use_amp=use_amp)

    def prep(xb):
        return _prep(pack, xb)

    model = build(kind, C, K).to(device)
    cnt = np.bincount(ytr.numpy(), minlength=K).clip(1)
    w = torch.tensor((cnt.sum() / (K * cnt)) ** 0.5, dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=ls)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=max(1, warmup)),
              torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup))], milestones=[max(1, warmup)])
    use_aux = (kind[1] == "mscaf" and kind[2].get("aux", False)) or (kind[1] == "mscar" and kind[2].get("aux", True))
    N = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            ix = perm[i:i + bs]
            if len(ix) < 2:
                continue
            xb, yb = augment(prep(Xtr[ix])), ytr[ix].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(xb, return_aux=True) if use_aux else model(xb)
            logits, aux = out if use_aux else (out, None)
            loss = crit(logits.float(), yb)
            if aux is not None:
                loss = loss + 0.3 * crit(aux.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    pack["model"] = model
    return pack


def _prep(pack, xb):
    x = (xb.to(pack["device"], non_blocking=True).float() - pack["mean"]) / pack["std"]
    return x[:, 0] if pack["inp"] == "fine" else x


def predict_dl(pack, Xte, return_probs=False, bs=256):
    import torch
    outs = []
    with torch.inference_mode(), torch.autocast(pack["device"].type, dtype=torch.bfloat16, enabled=pack["use_amp"]):
        for i in range(0, len(Xte), bs):
            lo = pack["model"](_prep(pack, Xte[i:i + bs])).float()
            outs.append((lo.softmax(1) if return_probs else lo.argmax(1)).cpu())
    return torch.cat(outs).numpy()


def train_predict_dl(kind, Xtr, ytr, Xte, K, epochs, bs, seed, device, **kw):
    """Cross-validation use: train on Xtr, return the last-epoch predictions for Xte."""
    return predict_dl(fit_dl(kind, Xtr, ytr, K, epochs, bs, seed, device, **kw), Xte)


def run_sklearn(name, Xtr, ytr, Xte, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    c = Xtr.shape[-1] // 2
    ftr, fte = Xtr[:, 0, :, c, c].astype(np.float32), Xte[:, 0, :, c, c].astype(np.float32)
    if name == "RF":
        m = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        return m.fit(ftr, ytr).predict(fte)
    sc = StandardScaler().fit(ftr)
    m = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")
    return m.fit(sc.transform(ftr), ytr).predict(sc.transform(fte))


# ----------------------------------------------------------------------------- bootstrap over polygons
def poly_cms(y, p, poly, K):
    ids = np.unique(poly)
    out = np.zeros((len(ids), K, K))
    idx = {v: i for i, v in enumerate(ids)}
    for yy, pp, g in zip(y, p, poly):
        out[idx[g], yy, pp] += 1
    return out


def boot_stats(cmA, cmB, B=2000, seed=0):
    """cmA/cmB: (P,K,K) per-polygon confusion tensors of two models. -> diff in OA and macro-F1 (A-B) with CI and two-sided p."""
    rng = np.random.default_rng(seed)
    P = len(cmA)
    d_oa, d_f1, oaA, f1A = [], [], [], []
    for _ in range(B):
        s = rng.integers(0, P, P)
        a, b = metrics(cmA[s].sum(0)), metrics(cmB[s].sum(0))
        d_oa.append(a[0] - b[0]); d_f1.append(a[2] - b[2]); oaA.append(a[0]); f1A.append(a[2])
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    p = lambda v: min(1.0, 2 * min((np.array(v) <= 0).mean(), (np.array(v) >= 0).mean()))
    return dict(d_oa=np.mean(d_oa), d_oa_ci=ci(d_oa), d_f1=np.mean(d_f1), d_f1_ci=ci(d_f1), p_oa=p(d_oa), p_f1=p(d_f1),
                oa_ci=ci(oaA), f1_ci=ci(f1A))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out_dir", default=os.path.join("outputs", "keezhadi"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--purge", type=int, default=16, help="remove training samples whose centre is closer than this (pixels, Chebyshev) to a test sample")
    ap.add_argument("--crop", type=int, default=32, help="centre-crop every window to this size (32 = full, 16 = 160 m; patch sizes above it are dropped)")
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--adopt", action="store_true", help="trust the existing preds/ files as belonging to this cache (after deleting stale ones)")
    a = ap.parse_args()
    specs = model_specs()
    names = a.only or list(specs)
    for n in names:
        if n not in specs:
            sys.exit(f"unknown model {n}; choose from {list(specs)}")
    os.makedirs(os.path.join(a.out_dir, "preds"), exist_ok=True)

    d = np.load(a.cache, allow_pickle=True)
    X, y, fold, poly = d["X"], d["y"], d["fold"], d["poly"]
    rows, cols, classes = d["row"], d["col"], [str(c) for c in d["class_names"]]
    K, F = len(classes), int(fold.max()) + 1
    import hashlib
    fp = hashlib.sha1(np.ascontiguousarray(np.concatenate([y, fold, rows, cols])).tobytes() + str(X.shape).encode()).hexdigest()[:16]
    idf = os.path.join(a.out_dir, "preds", "_cache_id.txt")
    have = glob.glob(os.path.join(a.out_dir, "preds", "*.npy"))
    if os.path.exists(idf):
        if open(idf).read().strip() != fp:
            sys.exit(f"{a.out_dir}\\preds holds predictions from a DIFFERENT cache. Use a new --out_dir or delete that preds folder.")
    elif have and not a.adopt:
        sys.exit(f"{len(have)} prediction files exist in {a.out_dir}\\preds but they are not tagged with this cache (left over from an earlier run?). "
                 "Delete the ones that are stale (re-run restores them) and run again with --adopt, or use a fresh --out_dir.")
    open(idf, "w").write(fp)
    if a.crop < X.shape[-1]:
        o = (X.shape[-1] - a.crop) // 2
        X = np.ascontiguousarray(X[..., o:o + a.crop, o:o + a.crop])
        print(f"windows cropped to {a.crop} x {a.crop} pixels")
    print(f"{len(y)} samples, {K} classes {classes}, {F} folds, X {X.shape}")

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    Xt = torch.from_numpy(X)
    try:
        if device.type == "cuda":
            Xt = Xt.to(device)
    except RuntimeError:
        print("(data kept in CPU memory)")
    yt = torch.from_numpy(y).long()

    # train/test index sets per fold
    splits = []
    for f in range(F):
        te = np.nonzero(fold == f)[0]
        tr = np.nonzero(fold != f)[0]
        dr = np.abs(rows[tr][:, None] - rows[te][None, :])
        dc = np.abs(cols[tr][:, None] - cols[te][None, :])
        near = (np.maximum(dr, dc) < a.purge).any(1)
        kept = tr[~near]
        print(f"fold {f}: test {len(te)} | train {len(kept)} (purged {int(near.sum())} of {len(tr)}); train per class "
              f"{np.bincount(y[kept], minlength=K).tolist()}")
        if len(np.unique(y[kept])) < K:
            print(f"  WARNING fold {f}: some classes have no training sample after the purge - lower --purge")
        splits.append((kept, te))

    for name in names:
        kind = specs[name][0]
        for sd in a.seeds:
            for f, (tr, te) in enumerate(splits):
                path = os.path.join(a.out_dir, "preds", f"{name}_f{f}_s{sd}.npy")
                if os.path.exists(path):
                    continue
                t0 = time.time()
                if kind in ("rf", "svm"):
                    p = run_sklearn(name, X[tr], y[tr], X[te], sd)
                else:
                    ti, ei = torch.from_numpy(tr), torch.from_numpy(te)
                    if Xt.device.type == "cuda":
                        ti, ei = ti.to(device), ei.to(device)
                    p = train_predict_dl(kind, Xt[ti], yt[torch.from_numpy(tr)], Xt[ei], K, a.epochs, a.batch_size, sd, device)
                np.save(path, np.asarray(p, dtype=np.int64))
                oa = (np.asarray(p) == y[te]).mean() * 100
                print(f"{name:11s} seed {sd} fold {f}: acc {oa:5.1f}%  ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- pool and score
    def pooled(name, sd):
        p = np.zeros(len(y), dtype=np.int64)
        for f, (_, te) in enumerate(splits):
            pf = os.path.join(a.out_dir, "preds", f"{name}_f{f}_s{sd}.npy")
            q = np.load(pf)
            if len(q) != len(te):
                sys.exit(f"{pf} has {len(q)} predictions but fold {f} has {len(te)} test samples: stale file from another cache - delete it and rerun")
            p[te] = q
        return p

    rows_out, per_cls, per_fold = [], {}, []
    cms_poly = {}
    for name in names:
        res = []
        for sd in a.seeds:
            p = pooled(name, sd)
            cm = conf(y, p, K)
            res.append(metrics(cm))
            for f, (_, te) in enumerate(splits):
                per_fold.append([name, sd, f, metrics(conf(y[te], p[te], K))[2], metrics(conf(y[te], p[te], K))[0]])
        oa, kp, mf = [np.array([r[i] for r in res]) for i in (0, 1, 2)]
        f1 = np.mean([r[3] for r in res], 0)
        per_cls[name] = f1
        p0 = pooled(name, a.seeds[0])
        cms_poly[name] = poly_cms(y, p0, poly, K)
        np.savetxt(os.path.join(a.out_dir, f"confusion_{name}.csv"), conf(y, p0, K), fmt="%d", delimiter=",",
                   header=",".join(classes), comments="")
        b = boot_stats(cms_poly[name], cms_poly[name], B=a.boot)
        rows_out.append([name, specs[name][1], oa.mean(), oa.std(), kp.mean(), mf.mean(), mf.std(), b["oa_ci"][0], b["oa_ci"][1],
                         b["f1_ci"][0], b["f1_ci"][1]])
    with open(os.path.join(a.out_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "label", "OA_%", "OA_seed_sd", "kappa", "macroF1_%", "macroF1_seed_sd", "OA_ci_lo", "OA_ci_hi", "F1_ci_lo", "F1_ci_hi"])
        w.writerows([[r[0], r[1]] + [f"{v:.3f}" for v in r[2:]] for r in rows_out])
    with open(os.path.join(a.out_dir, "perclass_f1.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model"] + classes)
        for n in names:
            w.writerow([n] + [f"{v:.1f}" for v in per_cls[n]])
    with open(os.path.join(a.out_dir, "perfold_macroF1.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "seed", "fold", "macroF1_%", "OA_%"])
        w.writerows([[r[0], r[1], r[2], f"{r[3]:.2f}", f"{r[4]:.2f}"] for r in per_fold])
    ref = a.ref if a.ref in names else names[-1]
    pair = []
    for n in names:
        if n == ref:
            continue
        b = boot_stats(cms_poly[ref], cms_poly[n], B=a.boot)
        pair.append([n, b["d_oa"], *b["d_oa_ci"], b["p_oa"], b["d_f1"], *b["d_f1_ci"], b["p_f1"]])
    with open(os.path.join(a.out_dir, f"paired_vs_{ref}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", f"dOA_{ref}-model", "lo", "hi", "p", f"dMacroF1_{ref}-model", "lo", "hi", "p"])
        w.writerows([[r[0]] + [f"{v:.3f}" for v in r[1:]] for r in pair])

    print("\n=== pooled out-of-fold results (mean over seeds; CI = 95% bootstrap over polygons, seed 0 predictions) ===")
    print(f"{'model':11s} {'OA %':>7s} {'seed sd':>7s} {'kappa':>6s} {'macroF1':>8s}  {'OA 95% CI':>14s}  {'F1 95% CI':>14s}")
    for r in rows_out:
        print(f"{r[0]:11s} {r[2]:7.1f} {r[3]:7.2f} {r[4]:6.3f} {r[5]:8.1f}  [{r[7]:5.1f},{r[8]:5.1f}]   [{r[9]:5.1f},{r[10]:5.1f}]")
    print(f"\npaired differences, {ref} minus model (95% CI over polygons; p two-sided):")
    for r in pair:
        print(f"  vs {r[0]:11s} dOA {r[1]:+5.1f} [{r[2]:+5.1f},{r[3]:+5.1f}] p={r[4]:.3f} | dMacroF1 {r[5]:+5.1f} [{r[6]:+5.1f},{r[7]:+5.1f}] p={r[8]:.3f}")
    print("\nper-class F1 %:")
    print(f"{'model':11s} " + " ".join(f"{c[:10]:>10s}" for c in classes))
    for n in names:
        print(f"{n:11s} " + " ".join(f"{v:10.1f}" for v in per_cls[n]))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
        mf = [r[5] for r in rows_out]
        lo = [r[5] - r[9] for r in rows_out]
        hi = [r[10] - r[5] for r in rows_out]
        ax[0].barh(range(len(names)), mf, xerr=[lo, hi], color="#5B8DB8", capsize=3)
        ax[0].set_yticks(range(len(names)))
        ax[0].set_yticklabels(names)
        ax[0].invert_yaxis()
        ax[0].set_xlabel("macro-F1 % (pooled, 95% CI over polygons)")
        M = np.array([per_cls[n] for n in names])
        im = ax[1].imshow(M, cmap="viridis", vmin=0, vmax=100, aspect="auto")
        ax[1].set_xticks(range(K))
        ax[1].set_xticklabels([c[:14] for c in classes], rotation=30, ha="right", fontsize=8)
        ax[1].set_yticks(range(len(names)))
        ax[1].set_yticklabels(names)
        for i in range(len(names)):
            for j in range(K):
                ax[1].text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="w" if M[i, j] < 60 else "k", fontsize=8)
        ax[1].set_title("per-class F1 %")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "fig_keezhadi.png"), dpi=140)
    except Exception as e:
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
