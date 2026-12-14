"""Fetch only the images in data/manifest.csv and save padded fish crops.

The Fishnet images zip is 36.4 GB, too big for Kaggle's working disk. S3 supports HTTP
range requests, so `remotezip` reads single JPEGs out of the remote zip. Full images are
never written to disk: each is decoded in memory, cropped, and discarded.
Resumable: crops that already exist are skipped, so just rerun after a disconnect.

Usage:
  python -m src.data.download_crops --config configs/default.yaml [--limit 200]
Outputs:
  data/crops/<crop_id>.jpg, data/crops_failures.csv (if any)
"""
import argparse
import io
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import load_config, set_seed

_local = threading.local()


def get_zip(cfg: dict):
    """One zip handle per thread (remotezip handles are not thread-safe)."""
    if not hasattr(_local, "zip"):
        local = cfg["source"].get("local_images_zip")
        if local:
            _local.zip = zipfile.ZipFile(local)
        else:
            from remotezip import RemoteZip

            _local.zip = RemoteZip(cfg["source"]["images_url"])
    return _local.zip


def crop_box(img: Image.Image, row, pad: float, long_side: int) -> Image.Image:
    W, H = img.size
    w, h = row.x_max - row.x_min, row.y_max - row.y_min
    x0 = max(0, int(row.x_min - pad * w))
    y0 = max(0, int(row.y_min - pad * h))
    x1 = min(W, int(row.x_max + pad * w))
    y1 = min(H, int(row.y_max + pad * h))
    crop = img.crop((x0, y0, x1, y1))
    s = long_side / max(crop.size)
    return crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BICUBIC)


def process_image(img_id: str, rows: pd.DataFrame, cfg: dict, out_dir: str) -> int:
    d = cfg["data"]
    for attempt in range(cfg["download"]["retries"]):
        try:
            data = get_zip(cfg).read(f"images/{img_id}.jpg")
            img = Image.open(io.BytesIO(data)).convert("RGB")
            for row in rows.itertuples():
                crop_box(img, row, d["crop_pad"], d["crop_long_side"]).save(
                    os.path.join(out_dir, f"{row.crop_id}.jpg"), quality=d["jpeg_quality"])
            return len(rows)
        except Exception:
            if hasattr(_local, "zip"):
                del _local.zip  # reopen on next try
            if attempt == cfg["download"]["retries"] - 1:
                raise
            time.sleep(2 ** attempt)
    return 0


def main(config_path: str, limit: int | None) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    out_dir = cfg["paths"]["crops_dir"]
    os.makedirs(out_dir, exist_ok=True)
    man = pd.read_csv(cfg["paths"]["manifest"])
    done = {f[:-4] for f in os.listdir(out_dir) if f.endswith(".jpg")}
    todo = man[~man["crop_id"].isin(done)]
    groups = list(todo.groupby("img_id"))
    if limit:
        groups = groups[:limit]
    print(f"{len(man):,} crops in manifest, {len(done):,} already saved, "
          f"{len(groups):,} images to fetch")
    failures = []
    with ThreadPoolExecutor(cfg["download"]["workers"]) as ex:
        futs = {ex.submit(process_image, i, r, cfg, out_dir): i for i, r in groups}
        for f in tqdm(as_completed(futs), total=len(futs), unit="img"):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                failures.append({"img_id": futs[f], "error": repr(e)[:200]})
    n_saved = sum(1 for f in os.listdir(out_dir) if f.endswith(".jpg"))
    print(f"Crops on disk: {n_saved:,} / {len(man):,}. Failed images: {len(failures)}")
    if failures:
        path = os.path.join(cfg["paths"]["data_dir"], "crops_failures.csv")
        pd.DataFrame(failures).to_csv(path, index=False)
        print(f"Failures listed in {path}; rerun this script to retry them.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only fetch N images (smoke test)")
    a = ap.parse_args()
    main(a.config, a.limit)
