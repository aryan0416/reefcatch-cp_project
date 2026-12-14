"""Near-duplicate audit: are crops in val/cal/test/unseen visually near-identical to TRAIN?

Group splitting should already prevent the same catch event appearing twice, but a fish
can span two adjacent sequences. This check measures what is left.
Method: 64-bit perceptual hash (pHash) of each crop; for each non-train crop, the minimum
Hamming distance to any train crop. Distance <= threshold counts as a near-duplicate.
Also checks cal vs test, since conformal needs those two to be exchangeable but not copies.
Distances are reported at several thresholds (0, 2, 4, 8) so you can see the whole
distribution, not just the one used for linking in splits.py.
Caveat: pHash on small crops of the same species on the same deck can give false hits,
so look at results/figures/leakage_pairs.png before trusting the number.

Usage:
  python -m src.data.check_leakage --config configs/default.yaml
Outputs:
  results/metrics/leakage_report.csv, results/figures/leakage_pairs.png
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import load_config, set_seed
from src.data.dedup import hex_to_u64, min_dist, phash_hex


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    thr = cfg["leakage"]["phash_max_hamming"]
    crops_dir = cfg["paths"]["crops_dir"]
    man = pd.read_csv(cfg["paths"]["manifest"])
    man["path"] = crops_dir + "/" + man["crop_id"] + ".jpg"
    man = man[man["path"].map(os.path.exists)].reset_index(drop=True)
    ph_path = cfg["paths"]["phash"]
    cache = pd.read_csv(ph_path) if os.path.exists(ph_path) else pd.DataFrame(columns=["crop_id", "phash"])
    man = man.merge(cache, on="crop_id", how="left")
    miss = man["phash"].isna()
    if miss.any():
        print(f"Hashing {int(miss.sum()):,} crops not in {ph_path} ...")
        man.loc[miss, "phash"] = [phash_hex(p) for p in tqdm(man.loc[miss, "path"], unit="crop")]
    H = hex_to_u64(man["phash"])

    rows, examples = [], []
    pairs = [("val", "train"), ("cal", "train"), ("test", "train"),
             ("unseen", "train"), ("test", "cal")]
    for q_split, r_split in pairs:
        q = man.index[man["split"] == q_split].to_numpy()
        r = man.index[man["split"] == r_split].to_numpy()
        if len(q) == 0 or len(r) == 0:
            continue
        d, j = min_dist(H[q], H[r])
        row = {"query": q_split, "reference": r_split, "n_query": len(q)}
        for t in sorted({0, 2, thr, 8}):
            row[f"d<={t}"] = int((d <= t).sum())
        row[f"frac_d<={thr}"] = round(float((d <= thr).mean()), 4)
        row["median_d"] = float(np.median(d))
        rows.append(row)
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
