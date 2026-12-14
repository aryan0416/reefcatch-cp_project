"""Fine-tune a timm backbone on the train split; early-stop on val macro-F1.

Design choices (short versions for the interview):
- ConvNeXt-Tiny (ImageNet-22k pretrain): strong transfer, fits a T4 at 224 px with fp16.
- Plain cross-entropy, no label smoothing: APS/RAPS read the softmax directly, and
  smoothing compresses it. Calibration is fixed afterwards by temperature scaling on val.
- Sampler weight n_c^-0.5: tail species (~150-300 train crops) are seen more often than
  their natural rate, but not fully balanced, so predicted probabilities do not swing far
  from the real class mix. Conformal validity does not depend on this choice.
- val is used only for early stopping + temperature; cal and test are never touched here.

Usage:
  python -m src.train --config configs/default.yaml [--smoke]
Outputs:
  results/checkpoints/best.pt, results/metrics/train_log.csv
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import load_config, set_seed
from src.dataset import CropDataset, build_transforms, load_manifest


def make_loaders(cfg: dict, smoke: bool):
    t = cfg["train"]
    man = load_manifest(cfg, ["train", "val"])
    tr, va = man[man["split"] == "train"], man[man["split"] == "val"]
    if smoke:
        tr = tr.groupby("label").head(8)
        va = va.groupby("label").head(4)
    counts = tr["label"].value_counts()
    w = tr["label"].map(lambda c: float(counts[c]) ** -t["sampler_power"]).to_numpy(dtype=np.float64).copy()
    g = torch.Generator().manual_seed(cfg["seed"])
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                    num_samples=len(tr), replacement=True, generator=g)
    kw = dict(num_workers=t["num_workers"], pin_memory=torch.cuda.is_available(),
              persistent_workers=t["num_workers"] > 0)
    dl_tr = DataLoader(CropDataset(tr, build_transforms(t["img_size"], True)),
                       batch_size=t["batch_size"], sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(CropDataset(va, build_transforms(t["img_size"], False)),
                       batch_size=t["batch_size"] * 2, shuffle=False, **kw)
    print(f"train {len(tr):,} crops, val {len(va):,} crops")
    return dl_tr, dl_va


@torch.no_grad()
def evaluate(model, loader, device, amp: bool):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss_sum += ce(logits.float(), y).item()
        n += len(y)
        ys.append(y.cpu())
        ps.append(logits.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return {"val_loss": loss_sum / n, "val_acc": float((y == p).mean()),
            "val_macro_f1": float(f1_score(y, p, average="macro"))}


def main(config_path: str, smoke: bool) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    t = cfg["train"]
    if smoke:
        t.update(epochs=1, pretrained=False, num_workers=0, batch_size=8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(t["amp"]) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    dl_tr, dl_va = make_loaders(cfg, smoke)
    n_cls = len(cfg["data"]["classes"])
    model = timm.create_model(t["backbone"], pretrained=t["pretrained"], num_classes=n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps = t["epochs"] * len(dl_tr)
    warm = t["warmup_epochs"] * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    ce = nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"])

    ckpt = t["checkpoint"]
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    log, best, bad, t0 = [], -1.0, 0, time.time()
    for epoch in range(t["epochs"]):
        model.train()
        run_loss, n = 0.0, 0
        for x, y, _ in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = ce(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(y)
            n += len(y)
        m = evaluate(model, dl_va, device, amp)
        m.update(epoch=epoch + 1, train_loss=run_loss / n, minutes=(time.time() - t0) / 60)
        log.append(m)
        print(f"epoch {epoch + 1:2d} | train loss {m['train_loss']:.3f} | val loss {m['val_loss']:.3f} "
              f"| val acc {m['val_acc']:.3f} | val macro-F1 {m['val_macro_f1']:.3f} | {m['minutes']:.1f} min",
              flush=True)
        if m["val_macro_f1"] > best:
            best, bad = m["val_macro_f1"], 0
            torch.save({"model": model.state_dict(), "backbone": t["backbone"], "num_classes": n_cls,
                        "classes": cfg["data"]["classes"], "epoch": epoch + 1, "val": m}, ckpt)
        else:
            bad += 1
        if bad >= t["patience"]:
            print(f"Early stop: no val macro-F1 gain for {bad} epochs.")
            break
        if (time.time() - t0) / 60 > t["max_train_minutes"]:
            print("Time budget reached; stopping.")
            break

    out = os.path.join(cfg["paths"]["results_dir"], "metrics")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
    print(f"Best val macro-F1 {best:.3f}; checkpoint {ckpt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check the pipeline")
    a = ap.parse_args()
    main(a.config, a.smoke)
