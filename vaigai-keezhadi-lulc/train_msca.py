"""
Train the multi-scale cross-attention model from the cached patches (run cache_patches.py first).

Usage:
  python train_msca.py --epochs 60 --batch_size 128 --out checkpoints/msca_vaigai.pt
Ablation without cross-scale attention:
  python train_msca.py --cross_depth 0 --out checkpoints/msca_nocross.pt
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
from dl_models import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_cache", default="data/cache/train_patches.npz")
    p.add_argument("--val_cache", default="data/cache/val_patches.npz")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--arch", default="msca", choices=["msca", "cnn", "vit", "crossvit"],
                   help="msca (default) or a baseline: cnn / vit / crossvit (see dl_models.py)")
    p.add_argument("--patch_sizes", type=int, nargs="+", default=[4, 8, 16],
                   help="patch size of each scale; must divide the window size (32)")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2, help="self-attention layers per scale")
    p.add_argument("--cross_depth", type=int, default=2, help="cross-scale attention blocks (0 = ablation)")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--bands", type=int, nargs="+", default=None,
                   help="1-based band numbers to use (default: all). e.g. --bands 1 2 3 ... 13")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/msca_vaigai.pt")
    return p.parse_args()


def augment(x):
    b = x.size(0)
    m = (torch.rand(b, device=x.device) < 0.5).view(-1, 1, 1, 1)
    x = torch.where(m, x.flip(3), x)
    m = (torch.rand(b, device=x.device) < 0.5).view(-1, 1, 1, 1)
    x = torch.where(m, x.flip(2), x)
    return torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), dims=(2, 3))


def evaluate(model, X, y, crit, use_amp, device_type, bs=512):
    model.eval()
    loss_sum, preds = 0.0, []
    with torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16, enabled=use_amp):
        for i in range(0, len(X), bs):
            logits = model(X[i:i + bs])
            loss_sum += crit(logits.float(), y[i:i + bs]).item() * logits.size(0)
            preds.append(logits.argmax(1))
    preds = torch.cat(preds)
    return loss_sum / len(X), (preds == y).float().mean().item(), preds.cpu().numpy()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device} | bf16 autocast: {use_amp}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tr, va = np.load(args.train_cache), np.load(args.val_cache)
    raster_bands = tr["X"].shape[1]
    sel = [b - 1 for b in args.bands] if args.bands else None
    if sel is not None:
        assert all(0 <= b < raster_bands for b in sel), f"--bands must be within 1..{raster_bands}"
        print(f"Using {len(sel)} of {raster_bands} bands: {args.bands}")
    Xtr = torch.from_numpy(tr["X"][:, sel] if sel else tr["X"]).float().to(device)
    ytr = torch.from_numpy(tr["y"]).long().to(device)
    Xva = torch.from_numpy(va["X"][:, sel] if sel else va["X"]).float().to(device)
    yva = torch.from_numpy(va["y"]).long().to(device)
    n_bands, img_size = Xtr.shape[1], Xtr.shape[-1]
    if sel is None:
        assert n_bands == config.N_BANDS, f"cache has {n_bands} bands, config.N_BANDS={config.N_BANDS}"
    print(f"train {tuple(Xtr.shape)} | val {tuple(Xva.shape)}")

    var, mean = torch.var_mean(Xtr, dim=(0, 2, 3))
    std = var.sqrt().clamp_min(1e-6)
    Xtr = (Xtr - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    Xva = (Xva - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    band_stats = {"mean": mean.tolist(), "std": std.tolist()}

    if args.arch == "msca":
        cfg = dict(n_bands=n_bands, n_classes=config.N_CLASSES, img_size=img_size,
                   patch_sizes=list(args.patch_sizes), dim=args.dim, depth=args.depth,
                   cross_depth=args.cross_depth, heads=args.heads, dropout=args.dropout)
    else:   # baselines use their own defaults (dl_models.py); only the shared options are passed
        cfg = dict(n_bands=n_bands, n_classes=config.N_CLASSES, img_size=img_size, dropout=args.dropout)
        if args.arch in ("vit", "crossvit") and args.patch_sizes != [4, 8, 16]:
            cfg["patch_sizes"] = list(args.patch_sizes)
    model = build_model(args.arch, **cfg).to(device)
    print(f"{args.arch}: params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.warmup > 0:
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt,
            [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=args.warmup),
             torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - args.warmup))],
            milestones=[args.warmup])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    train_crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_crit = nn.CrossEntropyLoss()

    out_dir = os.path.dirname(args.out) or "."
    log_path = os.path.join(out_dir, os.path.splitext(os.path.basename(args.out))[0] + "_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    best_acc, best_preds = 0.0, None
    N = len(Xtr)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(N, device=device)
        loss_sum, correct = 0.0, 0
        for i in range(0, N, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = augment(Xtr[idx]), ytr[idx]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
            loss = train_crit(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
        sched.step()
        tr_loss, tr_acc = loss_sum / N, correct / N
        v_loss, v_acc, v_preds = evaluate(model, Xva, yva, val_crit, use_amp, device.type)
        print(f"Epoch {epoch}/{args.epochs}: train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={v_loss:.4f} val_acc={v_acc:.4f} ({time.time() - t0:.1f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, tr_loss, tr_acc, v_loss, v_acc])

        if v_acc > best_acc:
            best_acc, best_preds = v_acc, v_preds
            torch.save({"arch": args.arch, "cfg": cfg, "model_state": model.state_dict(),
                        "band_stats": band_stats, "patch_size": img_size,
                        "n_bands": n_bands, "bands": sel, "raster_bands": raster_bands,
                        "n_classes": config.N_CLASSES,
                        "class_names": config.CLASS_NAMES}, args.out)
            print(f"  -> saved new best checkpoint (val_acc={v_acc:.4f})")

    cm = confusion_matrix(yva.cpu().numpy(), best_preds, labels=list(range(config.N_CLASSES)))
    print("\nConfusion matrix at best epoch (rows=true, cols=pred):")
    print("Classes:", config.CLASS_NAMES)
    print(cm)
    with open(os.path.join(out_dir, os.path.splitext(os.path.basename(args.out))[0] + "_confusion.json"), "w") as f:
        json.dump({"classes": config.CLASS_NAMES, "matrix": cm.tolist()}, f, indent=2)
    print(f"\nBest val accuracy: {best_acc:.4f}. Checkpoint: {args.out}")


if __name__ == "__main__":
    main()
