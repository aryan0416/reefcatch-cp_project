"""Fetch only the images in data/manifest.csv and save padded fish crops.

The Fishnet images zip is 36.4 GB, too big for Kaggle's working disk. S3 supports HTTP
range requests, so `remotezip` reads single JPEGs out of the remote zip. Full images are
never written to disk: each is decoded in memory, cropped, and discarded.
Resumable: crops that already exist are skipped, so just rerun after a disconnect.
Hang-proof: every HTTP request has a connect/read timeout, each image is retried with
backoff, and a watchdog restarts the fetch in a fresh process if no image finishes for
`stall_timeout` seconds (up to `max_restarts` times). Images that still fail are logged
to data/crops_failures.csv and skipped.

Usage:
  python -m src.data.download_crops --config configs/default.yaml [--limit 200]
Outputs:
  data/crops/<crop_id>.jpg, data/crops_failures.csv (if any)
"""
import argparse
import io
import os
import threading
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout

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

            dl = cfg["download"]
            # kwargs are passed to requests.get: (connect, read) timeout in seconds
            _local.zip = RemoteZip(cfg["source"]["images_url"],
                                   timeout=(dl.get("connect_timeout", 10), dl.get("read_timeout", 30)))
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
                final = os.path.join(out_dir, f"{row.crop_id}.jpg")
                tmp = final + ".part"  # atomic write: a killed process never leaves a half JPEG
                crop_box(img, row, d["crop_pad"], d["crop_long_side"]).save(
                    tmp, format="JPEG", quality=d["jpeg_quality"])
                os.replace(tmp, final)
            return len(rows)
        except Exception:
            if hasattr(_local, "zip"):
                del _local.zip  # reopen on next try
            if attempt == cfg["download"]["retries"] - 1:
                raise
            time.sleep(2 ** attempt)
    return 0


def run_once(cfg: dict, limit: int | None) -> int:
    """One fetch pass (runs in a child process). Returns 0 = finished, 3 = stalled."""
    out_dir = cfg["paths"]["crops_dir"]
    os.makedirs(out_dir, exist_ok=True)
    man = pd.read_csv(cfg["paths"]["manifest"])
    done = {f[:-4] for f in os.listdir(out_dir) if f.endswith(".jpg")}
    todo = man[~man["crop_id"].isin(done)]
    groups = list(todo.groupby("img_id"))
    if limit:
        groups = groups[:limit]
    print(f"{len(man):,} crops in manifest, {len(done):,} already saved, "
          f"{len(groups):,} images to fetch", flush=True)
    failures = []
    stall_timeout = cfg["download"].get("stall_timeout", 180)
    ex = ThreadPoolExecutor(cfg["download"]["workers"])
    futs = {ex.submit(process_image, i, r, cfg, out_dir): i for i, r in groups}
    try:
        for f in tqdm(as_completed(futs, timeout=stall_timeout), total=len(futs), unit="img"):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                failures.append({"img_id": futs[f], "error": repr(e)[:200]})
    except FuturesTimeout:
        # Threads stuck in a socket read cannot be killed from Python, so the whole
        # child process exits and the parent starts a fresh one (which resumes).
        print(f"\nWatchdog: no image finished in {stall_timeout}s; restarting fetch process.",
              flush=True)
        os._exit(3)
    ex.shutdown(wait=True)
    path = os.path.join(cfg["paths"]["data_dir"], "crops_failures.csv")
    if failures:
        pd.DataFrame(failures).to_csv(path, index=False)
        print(f"{len(failures)} image(s) failed after retries; listed in {path}")
    elif os.path.exists(path):
        os.remove(path)
    return 0


def remove_corrupt(out_dir: str) -> int:
    """Delete leftover .part files and crops that do not decode (e.g. from an interrupted run)."""
    if not os.path.isdir(out_dir):
        return 0
    bad = 0
    for f in tqdm(os.listdir(out_dir), desc="verify crops", unit="file", mininterval=5):
        path = os.path.join(out_dir, f)
        if f.endswith(".part"):
            os.remove(path)
            continue
        try:
            with Image.open(path) as im:
                im.load()
        except Exception:  # noqa: BLE001
            os.remove(path)
            bad += 1
    if bad:
        print(f"Removed {bad} unreadable crop(s); they will be fetched again.")
    return bad


def count_missing(cfg: dict) -> int:
    man = pd.read_csv(cfg["paths"]["manifest"], usecols=["crop_id", "img_id"])
    out_dir = cfg["paths"]["crops_dir"]
    done = {f[:-4] for f in os.listdir(out_dir) if f.endswith(".jpg")} if os.path.isdir(out_dir) else set()
    return man.loc[~man["crop_id"].isin(done), "img_id"].nunique()


def main(config_path: str, limit: int | None, child: bool) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    if child:
        sys.stdout.flush()
        os._exit(run_once(cfg, limit))
    # Supervisor: rerun the fetch in a fresh process until done or no progress is made.
    if not limit:
        remove_corrupt(cfg["paths"]["crops_dir"])
    max_restarts = cfg["download"].get("max_restarts", 10)
    for attempt in range(max_restarts + 1):
        before = count_missing(cfg)
        if before == 0:
            break
        cmd = [sys.executable, "-m", "src.data.download_crops", "--config", config_path, "--child"]
        if limit:
            cmd += ["--limit", str(limit)]
        code = subprocess.run(cmd).returncode
        after = count_missing(cfg)
        if code == 0 or limit:
            break
        if after >= before:
            print("No progress since last restart; stopping. Rerun later.")
            break
        print(f"Restart {attempt + 1}/{max_restarts}: {after:,} images still missing")
    man = pd.read_csv(cfg["paths"]["manifest"], usecols=["crop_id"])
    n_saved = sum(1 for f in os.listdir(cfg["paths"]["crops_dir"]) if f.endswith(".jpg"))
    print(f"Crops on disk: {n_saved:,} / {len(man):,}. Images still missing: {count_missing(cfg):,}")
    print("Later phases only use crops that exist on disk. Network failures are unrelated to\n"
          "species, so a few missing images do not bias cal vs test.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only fetch N images (smoke test)")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    main(a.config, a.limit, a.child)
