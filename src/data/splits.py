"""Build a leakage-safe crop manifest from the Fishnet v1.0.0 labels CSV.

Why not the official train/val/test flags?
  In foid_labels_v100.csv, 3,618 of 13,526 catch events (cam_id, seq_id) have boxes
  in more than one official split, and 8 images appear in both train and test.
  Frames are 1 fps video, so that is the same fish in train and test.

Our split:
  1. Hold out ~15% of CAMERAS entirely ("unseen" split) -> natural setting-shift test.
  2. On the remaining cameras, assign whole catch events (cam_id, seq_id) to
     train/val/cal/test = 60/10/15/15 with StratifiedGroupKFold.
     -> cal and test are i.i.d. draws of catch events from the same cameras,
        which is the exchangeability split conformal needs.
  3. Cap near-identical frames per (event, class) identically in every split.
  4. Cap dominant tuna classes in TRAIN only (never in cal/test: that would change
     the cal vs test class mix and break exchangeability).

Usage:
  python -m src.data.splits --config configs/default.yaml
Outputs:
  data/manifest.csv, results/metrics/split_counts.csv, results/metrics/split_report.json
"""
import argparse
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import load_config, set_seed


def ensure_labels(cfg: dict) -> str:
    path = cfg["paths"]["labels_csv"]
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    zpath = os.path.join(os.path.dirname(path), "foid_labels_v100.zip")
    print(f"Downloading labels -> {zpath}")
    urllib.request.urlretrieve(cfg["source"]["labels_url"], zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extract("foid_labels_v100.csv", os.path.dirname(path))
    return path


def load_boxes(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(ensure_labels(cfg))
    n_raw = len(df)
    df = df[df["label_l1"].isin(cfg["data"]["classes"])].copy()
    df["x_min"] = df["x_min"].clip(lower=0)
    df["y_min"] = df["y_min"].clip(lower=0)
    side = np.minimum(df["x_max"] - df["x_min"], df["y_max"] - df["y_min"])
    df = df[side >= cfg["data"]["min_box_side"]].copy()
    df["group"] = df["cam_id"].astype(str) + "_" + df["seq_id"].astype(str)
    df["crop_id"] = df["img_id"] + "_" + df["bbox_id"].astype(str)
    df = df.drop_duplicates("crop_id")
    print(f"Boxes: {n_raw:,} raw -> {len(df):,} kept ({len(cfg['data']['classes'])} classes, min side filter)")
    return df


def pick_unseen_cameras(df: pd.DataFrame, cfg: dict, seed: int) -> list:
    """Random cameras until ~unseen_cam_frac of crops, with no class losing > max_share."""
    frac = cfg["split"]["unseen_cam_frac"]
    max_share = cfg["split"]["unseen_max_class_share"]
    cls_total = df["label_l1"].value_counts()
    cam_counts = df.groupby("cam_id").size()
    for attempt in range(5000):
        rng = np.random.default_rng(seed + attempt)
        cams = rng.permutation(cam_counts.index.values)
        chosen, n = [], 0
        for c in cams:
            if n >= frac * len(df):
                break
            chosen.append(c)
            n += cam_counts[c]
        held = df[df["cam_id"].isin(chosen)]["label_l1"].value_counts()
        share = (held / cls_total).fillna(0)
        if share.max() <= max_share:
            print(f"Unseen cameras: {len(chosen)} cams, {n:,} crops "
                  f"({n / len(df):.1%}), found on attempt {attempt}")
            return sorted(int(c) for c in chosen)
    raise RuntimeError("No valid unseen-camera set found; relax unseen_max_class_share.")


def assign_seen_splits(seen: pd.DataFrame, cfg: dict, seed: int) -> pd.Series:
    """Whole catch events -> train/val/cal/test via StratifiedGroupKFold."""
    folds_cfg = cfg["split"]["folds"]
    n_folds = cfg["split"]["n_folds"]
    assert sum(folds_cfg.values()) == n_folds
    # stratify on each event's majority class
    major = seen.groupby("group")["label_l1"].agg(lambda s: s.value_counts().index[0])
    y = seen["group"].map(major)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=seen.index)
    for k, (_, idx) in enumerate(sgkf.split(seen, y, groups=seen["group"])):
        fold.iloc[idx] = k
    names = []
    for name, n in folds_cfg.items():
        names += [name] * n
    return fold.map(dict(enumerate(names)))


def cap_frames(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep <= k evenly spaced boxes (by frame) per (event, class). Same rule for every split."""
    df = df.sort_values(["group", "label_l1", "frame_id", "bbox_id"])
    keys = [df["group"], df["label_l1"]]
    n = df.groupby(keys)["frame_id"].transform("size").to_numpy()
    pos = df.groupby(keys).cumcount().to_numpy()
    # nearest of k evenly spaced target positions in [0, n-1]
    j = np.rint(pos * (k - 1) / np.maximum(n - 1, 1))
    target = np.rint(j * (n - 1) / (k - 1))
    keep = (n <= k) | (target == pos)
    return df[keep]


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    seed = cfg["seed"]
    set_seed(seed)
    df = load_boxes(cfg)

    unseen_cams = pick_unseen_cameras(df, cfg, seed)
    df["split"] = "unseen"
    seen_mask = ~df["cam_id"].isin(unseen_cams)
    df.loc[seen_mask, "split"] = assign_seen_splits(df[seen_mask], cfg, seed)

    n_before = len(df)
    df = cap_frames(df, cfg["data"]["max_crops_per_group_class"])
    print(f"Frame cap per (event, class): {n_before:,} -> {len(df):,} crops")

    cap = cfg["data"]["train_cap_per_class"]
    tr = df[df["split"] == "train"]
    tr = tr.sample(frac=1.0, random_state=seed)  # shuffle, then keep first `cap` per class
    tr_capped = tr[tr.groupby("label_l1").cumcount() < cap]
    df = pd.concat([tr_capped, df[df["split"] != "train"]])

    # ---- leakage assertions ----
    ev_splits = df.groupby("group")["split"].nunique()
    assert (ev_splits == 1).all(), "catch event in >1 split"
    img_splits = df.groupby("img_id")["split"].nunique()
    assert (img_splits == 1).all(), "image in >1 split"
    seen_cams = set(df.loc[df["split"] != "unseen", "cam_id"])
    assert not seen_cams & set(unseen_cams), "camera in both seen and unseen"

    classes = cfg["data"]["classes"]
    df["label"] = df["label_l1"].map({c: i for i, c in enumerate(classes)})
    df["seen_camera_in_train"] = df["cam_id"].isin(set(df.loc[df["split"] == "train", "cam_id"]))
    cols = ["crop_id", "img_id", "cam_id", "seq_id", "frame_id", "bbox_id", "group",
            "x_min", "y_min", "x_max", "y_max", "label_l1", "label", "fao_mfa",
            "split", "seen_camera_in_train"]
    df = df[cols].sort_values(["split", "label", "crop_id"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(cfg["paths"]["manifest"]), exist_ok=True)
    df.to_csv(cfg["paths"]["manifest"], index=False)

    order = ["train", "val", "cal", "test", "unseen"]
    counts = pd.crosstab(df["label_l1"], df["split"]).reindex(index=classes, columns=order).fillna(0).astype(int)
    counts.loc["TOTAL"] = counts.sum()
    events = df.groupby("split")["group"].nunique().reindex(order)
    cams = df.groupby("split")["cam_id"].nunique().reindex(order)
    out_dir = os.path.join(cfg["paths"]["results_dir"], "metrics")
    os.makedirs(out_dir, exist_ok=True)
    counts.to_csv(os.path.join(out_dir, "split_counts.csv"))
    report = {
        "n_crops": int(len(df)),
        "n_images": int(df["img_id"].nunique()),
        "unseen_cameras": unseen_cams,
        "events_per_split": events.astype(int).to_dict(),
        "cameras_per_split": cams.astype(int).to_dict(),
        "official_split_leak_note": "official flags put 3,618/13,526 catch events in >1 split; not used",
    }
    with open(os.path.join(out_dir, "split_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\nCrops per class and split:")
    print(counts.to_string())
    print("\nCatch events per split:", events.to_dict())
    print("Cameras per split:     ", cams.to_dict())
    print(f"Unique images to fetch: {df['img_id'].nunique():,}")
    print(f"Wrote {cfg['paths']['manifest']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
