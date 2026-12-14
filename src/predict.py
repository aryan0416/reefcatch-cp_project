"""Export logits for every eval split, fit temperature on val, report Phase 2 metrics.

Temperature scaling (one scalar T fitted on val by minimising NLL) only rescales logits,
so accuracy is unchanged; it makes softmax confidences honest. Fitted on val, never on
cal: conformal needs cal to be untouched by anything learned.

Also runs the Phase 1 follow-up leakage check: test accuracy for crops whose nearest
train crop is within pHash distance 8 vs further away. If near crops are much easier,
some near-duplicate leakage survived the dedup split.

Usage:
  python -m src.predict --config configs/default.yaml [--smoke]
Outputs:
  results/logits/{split}.npz  (crop_id, logits, label)
  results/metrics/temperature.json, phase2_metrics.csv, per_class_test.csv,
  leak_check_by_distance.csv, results/figures/confusion_test.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.config import load_config, set_seed
from src.data.dedup import hex_to_u64, min_dist
from src.dataset import CropDataset, build_transforms, load_manifest
from src.metrics import ece, nll, softmax, wilson


@torch.no_grad()
def get_logits(model, df, cfg, device, amp):
    t, p = cfg["train"], cfg["predict"]
    dl = DataLoader(CropDataset(df, build_transforms(t["img_size"], False)),
                    batch_size=p["batch_size"], shuffle=False, num_workers=t["num_workers"],
                    pin_memory=device.type == "cuda")
    out = []
    model.eval()
    for x, _, _ in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy()


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z = torch.as_tensor(logits, dtype=torch.float64)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def main(config_path: str, smoke: bool) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    p, classes = cfg["predict"], cfg["data"]["classes"]
    if smoke:
        cfg["train"]["num_workers"] = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    ck = torch.load(cfg["train"]["checkpoint"], map_location="cpu", weights_only=False)
    model = timm.create_model(ck["backbone"], pretrained=False, num_classes=ck["num_classes"])
    model.load_state_dict(ck["model"])
    model.to(device)
    print(f"Loaded checkpoint from epoch {ck['epoch']} (val macro-F1 {ck['val']['val_macro_f1']:.3f})")

    man = load_manifest(cfg, p["splits"])
    if smoke:
        man = man.groupby(["split", "label"]).head(3).reset_index(drop=True)
    os.makedirs(p["logits_dir"], exist_ok=True)
    data = {}
    for s in p["splits"]:
        df = man[man["split"] == s].reset_index(drop=True)
        lg = get_logits(model, df, cfg, device, amp)
        np.savez_compressed(os.path.join(p["logits_dir"], f"{s}.npz"),
                            crop_id=df["crop_id"].to_numpy(), logits=lg, label=df["label"].to_numpy())
        data[s] = (df, lg)
        print(f"{s}: {len(df):,} crops -> logits saved")

    T = fit_temperature(data["val"][1], data["val"][0]["label"].to_numpy())
    out_m = os.path.join(cfg["paths"]["results_dir"], "metrics")
    out_f = os.path.join(cfg["paths"]["results_dir"], "figures")
    os.makedirs(out_m, exist_ok=True)
    os.makedirs(out_f, exist_ok=True)
    json.dump({"temperature": T, "fitted_on": "val"}, open(os.path.join(out_m, "temperature.json"), "w"))
    print(f"Temperature fitted on val: T = {T:.3f}")

    rows = []
    for s, (df, lg) in data.items():
        y = df["label"].to_numpy()
        p1, pT = softmax(lg), softmax(lg, T)
        pred = lg.argmax(1)
        k = int((pred == y).sum())
        lo, hi = wilson(k, len(y))
        rows.append({"split": s, "n": len(y), "acc": k / len(y), "acc_lo95": lo, "acc_hi95": hi,
                     "macro_f1": f1_score(y, pred, average="macro", labels=range(len(classes))),
                     "nll_raw": nll(p1, y), "nll_T": nll(pT, y),
                     "ece_raw": ece(p1, y, p["ece_bins"]), "ece_T": ece(pT, y, p["ece_bins"])})
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(out_m, "phase2_metrics.csv"), index=False)
    print(met.round(4).to_string(index=False))

    # per-class on test, with event counts (effective sample size is events, not crops)
    df, lg = data["test"]
    y, pred = df["label"].to_numpy(), lg.argmax(1)
    pc = []
    for c, name in enumerate(classes):
        m = y == c
        k, n = int((pred[m] == c).sum()), int(m.sum())
        lo, hi = wilson(k, n)
        pc.append({"class": name, "n_crops": n, "n_events": int(df.loc[m, "super_group"].nunique()),
                   "recall": k / n if n else np.nan, "recall_lo95": lo, "recall_hi95": hi})
    pc = pd.DataFrame(pc)
    pc.to_csv(os.path.join(out_m, "per_class_test.csv"), index=False)
    print(pc.round(3).to_string(index=False))

    cm = confusion_matrix(y, pred, labels=range(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Test confusion matrix (row-normalised)")
    plt.tight_layout()
    fig.savefig(os.path.join(out_f, "confusion_test.png"), dpi=120)

    # leakage follow-up: accuracy by distance to nearest train crop
    ph_path = cfg["paths"]["phash"]
    if os.path.exists(ph_path):
        ph = pd.read_csv(ph_path).set_index("crop_id")["phash"]
        tr_ids = pd.read_csv(cfg["paths"]["manifest"]).query("split == 'train'")["crop_id"]
        ref = hex_to_u64(ph.reindex(tr_ids).dropna())
        leak = []
        for s in ["cal", "test"]:
            df, lg = data[s]
            q = ph.reindex(df["crop_id"])
            ok = q.notna().to_numpy()
            d, _ = min_dist(hex_to_u64(q[ok]), ref)
            correct = (lg.argmax(1) == df["label"].to_numpy())[ok]
            for name, m in [(f"d<={p['leak_check_hamming']}", d <= p["leak_check_hamming"]),
                            (f"d>{p['leak_check_hamming']}", d > p["leak_check_hamming"])]:
                k, n = int(correct[m].sum()), int(m.sum())
                lo, hi = wilson(k, n)
                leak.append({"split": s, "group": name, "n": n, "acc": k / n if n else np.nan,
                             "lo95": lo, "hi95": hi})
        leak = pd.DataFrame(leak)
        leak.to_csv(os.path.join(out_m, "leak_check_by_distance.csv"), index=False)
        print("\nLeakage follow-up (accuracy by distance to nearest train crop):")
        print(leak.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.config, a.smoke)
