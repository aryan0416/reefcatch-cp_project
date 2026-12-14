# Data

Source: **The Nature Conservancy (2022): Fishnet Open Images Dataset v1.0.0**, https://www.fishnet.ai/
Licence: CC BY-SA 4.0 (per the fishnet.ai download page). No images or crops are committed to this repo.

Rebuild everything with:
```
python -m src.data.splits          # labels CSV -> data/manifest.csv (leakage-safe split)
python -m src.data.download_crops  # fetch only needed images via HTTP range requests, save crops
python -m src.data.check_leakage   # pHash near-duplicate audit
```
