# Data

Source: **The Nature Conservancy (2022): Fishnet Open Images Dataset v1.0.0**, https://www.fishnet.ai/
Licence: CC BY-SA 4.0 (per the fishnet.ai download page). No images or crops are committed to this repo.

## Pipeline
```
python -m src.data.splits          # pass 1: labels CSV -> manifest (catch-event groups)
python -m src.data.download_crops  # fetch only needed images via HTTP range requests, save crops
python -m src.data.dedup           # pHash every crop -> data/phash.csv
python -m src.data.splits          # pass 2: merge events linked by near-duplicates, re-split
python -m src.data.check_leakage   # audit: nearest-train pHash distance per split
```

## Why two passes
The official train/val/test flags put 3,618 of 13,526 catch events in more than one split.
Splitting by catch event (cam_id, seq_id) was not enough either: the first audit found
pixel-identical crops under different seq_ids (about 8% of val/cal/test crops within
pHash distance 4 of a train crop). Pass 2 links crops with pHash distance <= 4, plus
identical (camera, label, pixel box) records, merges the linked catch events into
super-groups (union-find), and holds out linked cameras together.

## Choice of link threshold
Distance 4 is below the percolation point of the similarity graph:

| link_hamming | largest super-group | held-out camera share |
|---|---|---|
| 4 | 2.0% of crops | 15.0% (as configured) |
| 6 | 15.9% | 5.9% (giant component blocks the holdout) |
| 8 | 50.2% | 0.7% |

## Residual risk
After pass 2 there are no cross-split pairs at distance <= 4. About 6-7% of eval crops still
have a train crop at distance 5-8. Visual inspection shows these are mostly different fish
on the same deck (shared background and lighting), with a few likely true repeats. Phase 2
reports accuracy separately for eval crops with nearest-train distance <= 8 vs > 8: a large
gap would indicate remaining leakage.
