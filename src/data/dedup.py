"""Perceptual hashing of crops + near-duplicate search, shared by splits and the leakage audit.

Usage (hash every downloaded crop, cached and resumable):
  python -m src.data.dedup --config configs/default.yaml
Output:
  data/phash.csv  (crop_id, phash as 16-char hex)
"""
import argparse
import os
from multiprocessing import Pool

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import load_config


def phash_hex(path: str) -> str | None:
    try:
        return str(imagehash.phash(Image.open(path)))  # 64-bit hash as 16 hex chars
    except Exception:  # noqa: BLE001  unreadable crop: rerun download_crops to refetch
        return None


def hex_to_u64(hex_series) -> np.ndarray:
    return np.array([int(h, 16) for h in hex_series], dtype=np.uint64)


def popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(x)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def near_pairs(H: np.ndarray, thr: int, chunk: int = 256):
    """All index pairs (i < j) with Hamming(H[i], H[j]) <= thr."""
    I, J = [], []
    for s in tqdm(range(0, len(H), chunk), desc="pairs", unit="chunk"):
        q = H[s:s + chunk]
        d = popcount(q[:, None] ^ H[None, s:])          # compare only with j >= s
        ii, jj = np.nonzero(d <= thr)
        jj = jj + s
        ii = ii + s
        keep = jj > ii
        I.append(ii[keep])
        J.append(jj[keep])
    return np.concatenate(I), np.concatenate(J)


def min_dist(query: np.ndarray, ref: np.ndarray, chunk: int = 256):
    best_d = np.empty(len(query), dtype=np.int64)
    best_j = np.empty(len(query), dtype=np.int64)
    for s in range(0, len(query), chunk):
        d = popcount(query[s:s + chunk, None] ^ ref[None, :]).astype(np.int64)
        best_j[s:s + chunk] = d.argmin(1)
        best_d[s:s + chunk] = d.min(1)
    return best_d, best_j


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    crops_dir = cfg["paths"]["crops_dir"]
    out = cfg["paths"]["phash"]
    have = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["crop_id", "phash"])
    done = set(have["crop_id"])
    ids = sorted(f[:-4] for f in os.listdir(crops_dir) if f.endswith(".jpg"))
    todo = [c for c in ids if c not in done]
    print(f"{len(ids):,} crops on disk, {len(done):,} already hashed, hashing {len(todo):,}")
    if todo:
        paths = [os.path.join(crops_dir, c + ".jpg") for c in todo]
        with Pool(os.cpu_count()) as pool:
            hashes = list(tqdm(pool.imap(phash_hex, paths, chunksize=256), total=len(paths), unit="crop"))
        new = pd.DataFrame({"crop_id": todo, "phash": hashes})
        bad = new["phash"].isna().sum()
        if bad:
            print(f"WARNING: {bad} unreadable crops skipped; run download_crops again to refetch them.")
        have = pd.concat([have, new.dropna()])
        have.to_csv(out, index=False)
    print(f"Wrote {out} ({len(have):,} hashes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
