"""Near-duplicate audit: are crops in val/cal/test/unseen visually near-identical to TRAIN?

Group splitting should already prevent the same catch event appearing twice, but a fish
can span two adjacent sequences. This check measures what is left.
Method: 64-bit perceptual hash (pHash) of each crop; for each non-train crop, the minimum
Hamming distance to any train crop. Distance <= threshold counts as a near-duplicate.
Also checks cal vs test, since conformal needs those two to be exchangeable but not copies.
Caveat: pHash on small crops of the same species on the same deck can give false hits,
so look at results/figures/leakage_pairs.png before trusting the number.

Usage:
  python -m src.data.check_leakage --config configs/default.yaml
Outputs:
  results/metrics/leakage_report.csv, results/figures/leakage_pairs.png
"""
import argparse
import os

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import load_config, set_seed


def phash64(path: str) -> np.uint64:
    bits = imagehash.phash(Image.open(path)).hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(x)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def min_dist(query: np.ndarray, ref: np.ndarray, chunk: int = 512):
    best_d = np.empty(len(query), dtype=np.int64)
    best_j = np.empty(len(query), dtype=np.int64)
    for s in range(0, len(query), chunk):
        d = popcount(query[s:s + chunk, None] ^ ref[None, :]).astype(np.int64)
        best_j[s:s + chunk] = d.argmin(1)
        best_d[s:s + chunk] = d.min(1)
    return best_d, best_j


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    thr = cfg["leakage"]["phash_max_hamming"]
    crops_dir = cfg["paths"]["crops_dir"]
    man = pd.read_csv(cfg["paths"]["manifest"])
    man["path"] = crops_dir + "/" + man["crop_id"] + ".jpg"
    man = man[man["path"].map(os.path.exists)].reset_index(drop=True)
    print(f"Hashing {len(man):,} crops ...")
    man["h"] = [phash64(p) for p in tqdm(man["path"], unit="crop")]
    H = man["h"].to_numpy(dtype=np.uint64)

    rows, examples = [], []
    pairs = [("val", "train"), ("cal", "train"), ("test", "train"),
             ("unseen", "train"), ("test", "cal")]
    for q_split, r_split in pairs:
        q = man.index[man["split"] == q_split].to_numpy()
        r = man.index[man["split"] == r_split].to_numpy()
        if len(q) == 0 or len(r) == 0:
            continue
        d, j = min_dist(H[q], H[r])
        exact = int((d == 0).sum())
        near = int((d <= thr).sum())
        same_label = int(((d <= thr) & (man.loc[q, "label"].to_numpy()
                                         == man.loc[r[j], "label"].to_numpy())).sum())
        rows.append({"query": q_split, "reference": r_split, "n_query": len(q),
                     "exact_dupes": exact, f"near_dupes_le{thr}": near,
                     "near_dupe_frac": round(near / len(q), 4),
                     "near_dupes_same_label": same_label})
        for k in np.argsort(d)[:4]:
            examples.append((man.loc[q[k], "path"], man.loc[r[j[k]], "path"],
                             f"{q_split} vs {r_split}  d={d[k]}"))

    rep = pd.DataFrame(rows)
    out_m = os.path.join(cfg["paths"]["results_dir"], "metrics")
    out_f = os.path.join(cfg["paths"]["results_dir"], "figures")
    os.makedirs(out_m, exist_ok=True)
    os.makedirs(out_f, exist_ok=True)
    rep.to_csv(os.path.join(out_m, "leakage_report.csv"), index=False)
    print(rep.to_string(index=False))

    n = len(examples)
    fig, axes = plt.subplots(n, 2, figsize=(6, 1.6 * n))
    for i, (a, b, title) in enumerate(examples):
        for ax, p in zip(axes[i] if n > 1 else axes, (a, b)):
            ax.imshow(Image.open(p))
            ax.axis("off")
        (axes[i][0] if n > 1 else axes[0]).set_title(title, fontsize=8, loc="left")
    plt.tight_layout()
    fig.savefig(os.path.join(out_f, "leakage_pairs.png"), dpi=110)
    print(f"Closest pairs saved to {out_f}/leakage_pairs.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
