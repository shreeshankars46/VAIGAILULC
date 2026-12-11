"""
Train MSCA-F on the pyramid caches (cache_pyramid.py).  Several --train_cache files are concatenated, which is how you train ONE model on
several years (about 6x the samples; the spatial-block split is year-independent, so validation blocks stay unseen).

  python train_msca_f.py --train_cache data\\cache_pyr_2025\\train_patches.npz --val_cache data\\cache_pyr_2025\\val_patches.npz ^
      --epochs 30 --out checkpoints\\mscaf\\mscaf.pt
  multi-year:  --train_cache data\\cache_pyr_2021\\train_patches.npz data\\cache_pyr_2022\\train_patches.npz ... (all years incl. 2025)
Ablation switches: --scales 0 | 0 1 2 | 0 1 | 0 2   --cross none|fine2ctx|all   --readout mean|centre|attn   --scale_drop 0.3   --aux 0.3
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

import config
from msca_f import build_mscaf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_cache", nargs="+", required=True)
    p.add_argument("--val_cache", required=True)
    p.add_argument("--max_per_cache", type=int, default=0, help="subsample each train cache to this many samples (0 = all)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--scales", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--cross", default="fine2ctx", choices=["fine2ctx", "all", "none"])
    p.add_argument("--readout", default="attn", choices=["mean", "centre", "attn"])
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--ctx_depth", type=int, default=1)
    p.add_argument("--cross_depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--drop_path", type=float, default=0.1)
    p.add_argument("--scale_drop", type=float, default=0.0, help="probability of hiding each context scale per sample (training only)")
    p.add_argument("--aux", type=float, default=0.0, help="weight of the auxiliary fine-only loss (0 = off)")
    p.add_argument("--bands", type=int, nargs="+", default=None, help="1-based bands to use (default all)")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/mscaf/mscaf.pt")
    return p.parse_args()


def load(paths, sel, per):
    Xs, ys = [], []
    rng = np.random.default_rng(0)
    for f in paths:
        d = np.load(f)
        X, y = d["X"], d["y"]
        if per and len(y) > per:
            idx = np.sort(rng.choice(len(y), per, replace=False))
            X, y = X[idx], y[idx]
        Xs.append(X[:, :, sel] if sel else X)
        ys.append(y)
    return torch.from_numpy(np.concatenate(Xs)), torch.from_numpy(np.concatenate(ys)).long()


def to_dev(X, device):
    try:
        return X.to(device)
    except RuntimeError:
        print("  (data does not fit on the GPU: kept in CPU memory)")
        return X.pin_memory() if device.type == "cuda" else X


def augment(x):                                   # same flip / rotation for every scale (x: B,S,C,H,W)
    b = x.size(0)
    m = (torch.rand(b, device=x.device) < 0.5).view(-1, 1, 1, 1, 1)
    x = torch.where(m, x.flip(4), x)
    m = (torch.rand(b, device=x.device) < 0.5).view(-1, 1, 1, 1, 1)
    x = torch.where(m, x.flip(3), x)
    return torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), dims=(3, 4))


def prep(xb, mean, std, device):
    return (xb.to(device, non_blocking=True).float() - mean) / std


def evaluate(model, X, y, mean, std, crit, use_amp, device, bs=512):
    model.eval()
    loss_sum, preds = 0.0, []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        for i in range(0, len(X), bs):
            logits = model(prep(X[i:i + bs], mean, std, device))
            yb = y[i:i + bs].to(device)
            loss_sum += crit(logits.float(), yb).item() * logits.size(0)
            preds.append(logits.argmax(1))
    preds = torch.cat(preds)
    return loss_sum / len(X), (preds.cpu() == y).float().mean().item(), preds.cpu().numpy()


def main():
    a = parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not a.no_amp
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    print(f"device {device} | bf16 {use_amp}")

    sel = [b - 1 for b in a.bands] if a.bands else None
    raw_bands = np.load(a.train_cache[0])["X"].shape[2]
    Xtr, ytr = load(a.train_cache, sel, a.max_per_cache)
    Xva, yva = load([a.val_cache], sel, 0)
    n_bands = Xtr.shape[2]
    print(f"train {tuple(Xtr.shape)} | val {tuple(Xva.shape)} | scales used {a.scales} | cross {a.cross} | readout {a.readout}")

    idx = torch.randperm(len(Xtr))[:4000]
    s0 = Xtr[idx, 0].float()                                                        # band statistics from the full-resolution scale
    var, mean = torch.var_mean(s0, dim=(0, 2, 3))
    std = var.sqrt().clamp_min(1e-6)
    mean, std = mean.view(1, 1, -1, 1, 1).to(device), std.view(1, 1, -1, 1, 1).to(device)
    Xtr, Xva = to_dev(Xtr, device), to_dev(Xva, device)
    ytr = ytr.to(Xtr.device)

    cfg = dict(n_bands=n_bands, n_classes=config.N_CLASSES, img_size=Xtr.shape[-1], scales=a.scales, patch=a.patch, dim=a.dim,
               depth=a.depth, ctx_depth=a.ctx_depth, cross_depth=a.cross_depth, heads=a.heads, dropout=a.dropout,
               drop_path=a.drop_path, cross=a.cross, readout=a.readout, scale_drop=a.scale_drop, aux=a.aux > 0)
    model = build_mscaf(**cfg).to(device)
    print(f"MSCA-F params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=max(1, a.warmup)),
              torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs - a.warmup))], milestones=[max(1, a.warmup)])
    crit_tr, crit_va = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing), nn.CrossEntropyLoss()

    stem = os.path.splitext(a.out)[0]
    with open(stem + "_log.csv", "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
    best, best_preds, N = 0.0, None, len(Xtr)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(N)
        ls, ok = 0.0, 0
        for i in range(0, N, a.batch_size):
            ix = perm[i:i + a.batch_size].to(Xtr.device)
            xb = augment(prep(Xtr[ix], mean, std, device))
            yb = ytr[ix].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(xb, return_aux=a.aux > 0)
            logits, aux = out if a.aux > 0 else (out, None)
            loss = crit_tr(logits.float(), yb)
            if aux is not None:
                loss = loss + a.aux * crit_tr(aux.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ls += loss.item() * len(yb)
            ok += (logits.argmax(1) == yb).sum().item()
        sched.step()
        vl, va, vp = evaluate(model, Xva, yva, mean, std, crit_va, use_amp, device)
        print(f"Epoch {ep}/{a.epochs}: train_loss={ls / N:.4f} train_acc={ok / N:.4f} val_loss={vl:.4f} val_acc={va:.4f} ({time.time() - t0:.1f}s)")
        with open(stem + "_log.csv", "a", newline="") as f:
            csv.writer(f).writerow([ep, ls / N, ok / N, vl, va])
        if va > best:
            best, best_preds = va, vp
            torch.save({"arch": "mscaf", "cfg": cfg, "model_state": model.state_dict(), "bands": sel, "n_bands": n_bands,
                        "raster_bands": raw_bands,
                        "band_stats": {"mean": mean.flatten().tolist(), "std": std.flatten().tolist()},
                        "n_classes": config.N_CLASSES, "class_names": config.CLASS_NAMES}, a.out)
            print(f"  -> saved new best checkpoint (val_acc={va:.4f})")
    cm = confusion_matrix(yva.numpy(), best_preds, labels=list(range(config.N_CLASSES)))
    print("\nConfusion matrix at best epoch (rows=true, cols=pred):\n", cm)
    json.dump({"classes": config.CLASS_NAMES, "matrix": cm.tolist()}, open(stem + "_confusion.json", "w"), indent=2)
    print(f"\nBest val accuracy: {best:.4f}. Checkpoint: {a.out}")


if __name__ == "__main__":
    main()
