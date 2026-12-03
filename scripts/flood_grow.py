"""Cleans up a model's flood map using elevation (no training).

1. Seeds: areas the model is very sure are flood. The biggest ones are the main water.
2. Water level: estimated from the ground height under the main water, in 500 m blocks.
3. Remove: predicted flood more than 2 m above that level that isn't connected to trusted water.
4. Add: low ground connected to trusted water.
5. Safety limits: skip a step if it would add more than 3x or remove more than 30% of the model's flood.

"""
import argparse

import numpy as np
import rasterio
from scipy import ndimage

from dataset import DATA_DIR
from predict import pred_path

CROSS = ndimage.generate_binary_structure(2, 1)

SEED_P = 0.9          # probability for a seed
MIN_SEED_M2 = 2000    # smallest seed area (m^2)
MAIN_FRAC = 0.5       # biggest seeds that make up this share of seed area = main water


BLOCK_M = 500         # block size for the water level (m)
N_MIN = 50            # min seed pixels for a block to get its own level
Q_ADD = 75            # percentile of main-water height used for adding
Q_KEEP = 97           # percentile used for removing
KEEP_M = 2.0          # flood more than this many m above the level gets removed
P_FLOOR = 0.05        # never add pixels the model gives less than this
DRY_P = 0.02          # probability below this = sure dry
DRY_Q = 10            # percentile of sure-dry height that caps the water level
DRY_N = 500           # min sure-dry pixels for a block to be capped
MAX_ADD = 3.0         # skip adding if it would add more than 3x the model's flood
MAX_REMOVE = 0.3      # skip removing if it would remove more than 30% of it
MAX_BASE = 0.8        # skip removing if the model already says more than 80% is flood


def remove_small(mask, min_px):

    if min_px <= 1 or not mask.any():
        return mask
    lab, n = ndimage.label(mask, CROSS)

    keep = np.bincount(lab.ravel()) >= min_px
    keep[0] = False
    return keep[lab]


def blend(blocks, shape, block):
    """Smoothly spreads one value per block over every pixel."""
    H, W = shape

    yy = np.clip((np.arange(H) + 0.5) / block - 0.5, 0, blocks.shape[0] - 1)
    xx = np.clip((np.arange(W) + 0.5) / block - 0.5, 0, blocks.shape[1] - 1)
    rows = np.stack([np.interp(xx, np.arange(blocks.shape[1]), r) for r in blocks])

    out = np.empty((H, W), np.float32)
    ys = np.arange(blocks.shape[0])
    for x0 in range(0, W, 512):  # in chunks to save memory
        out[:, x0:x0 + 512] = np.stack([np.interp(yy, ys, rows[:, x]) for x in range(x0, min(W, x0 + 512))], axis=1)

    return out


def block_stat(values, mask, block, q, n_min):
    """q-th percentile of values[mask] in each block, NaN if the block has fewer than n_min pixels."""
    H, W = values.shape
    nby, nbx = -(-H // block), -(-W // block)
    out = np.full((nby, nbx), np.nan, np.float32)

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return out
    b = (ys // block) * nbx + (xs // block)
    v = values[ys, xs]
    order = np.lexsort((v, b))

    b, v = b[order], v[order]

    starts = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])

    ends = np.r_[starts[1:], b.size]

    for s, e in zip(starts, ends):
        if e - s >= n_min:
            out.flat[b[s]] = v[s + int(round(q / 100 * (e - s - 1)))]
    return out


def water_level(dem, seeds, block, q, n_min):
    """Water height for every pixel, or None if there are no seeds."""
    lev = block_stat(dem, seeds, block, q, n_min)
    nan = np.isnan(lev)

    if nan.all():
        return None
    if nan.any():  # empty blocks copy the nearest block
        idx = ndimage.distance_transform_edt(nan, return_distances=False, return_indices=True)
        lev = lev[tuple(idx)]

    return blend(lev, dem.shape, block)


def clean_map(p, dem, has_data, cut, px_m=2.0):
    """Returns the cleaned flood mask (True = flood)."""
    base = (p > cut) & has_data
    seeds = remove_small((p >= SEED_P) & has_data, MIN_SEED_M2 / px_m ** 2)
    lab, n = ndimage.label(seeds, CROSS)
    if n == 0:
        return base

    # main water = the biggest seeds
    sizes = np.bincount(lab.ravel())[1:].astype(float)
    order = np.argsort(-sizes)

    k = int(np.searchsorted(np.cumsum(sizes[order]) / sizes.sum(), MAIN_FRAC)) + 1

    is_main = np.zeros(n + 1, bool)

    is_main[order[:k] + 1] = True

    main = is_main[lab]

    block = max(8, int(round(BLOCK_M / px_m)))
    lvl_add = water_level(dem, main, block, Q_ADD, N_MIN)

    lvl_keep = water_level(dem, main, block, Q_KEEP, N_MIN)

    if lvl_add is None:
        lvl_add = lvl_keep = water_level(dem, main, block, Q_KEEP, 1)

    # trusted water = main water + seeds that sit near the water level
    ids = np.arange(1, n + 1)
    ok = np.zeros(n + 1, bool)
    ok[1:] = np.asarray(ndimage.median(dem, lab, ids)) <= np.asarray(ndimage.median(lvl_keep, lab, ids)) + KEEP_M

    trusted = (ok | is_main)[lab]

    # remove flood that is too high
    kept = base & ((dem <= lvl_keep + KEEP_M) | trusted) & ~(seeds & ~trusted)
    if base.sum() > MAX_BASE * max(has_data.sum(), 1) or (base & ~kept).sum() > MAX_REMOVE * max(base.sum(), 1):
        kept = base

    # sure-dry ground caps the water level
    cap = block_stat(dem, (p <= DRY_P) & has_data, block, DRY_Q, DRY_N)
    if not np.isnan(cap).all():
        cap = np.where(np.isnan(cap), np.inf, cap)
        lvl_add = np.minimum(lvl_add, np.repeat(np.repeat(cap, block, 0), block, 1)[:dem.shape[0], :dem.shape[1]])

    # add low ground connected to trusted water
    cand = ((dem <= lvl_add) & has_data & (p >= P_FLOOR)) | trusted
    lab2, n2 = ndimage.label(cand, CROSS)

    hit = np.zeros(n2 + 1, bool)

    hit[np.unique(lab2[trusted])] = True

    hit[0] = False

    added = hit[lab2] & ~kept
    if added.sum() > MAX_ADD * max(base.sum(), 1):
        added[:] = False
    return kept | added


def iou_line(flood, label):
    k = label != -1
    f, d = label == 1, label == 0
    fi = (flood & f).sum() / max(((flood | f) & k).sum(), 1)

    di = (~flood & d).sum() / max(((~flood | d) & k).sum(), 1)
    
    return f"flood IoU {fi:.3f}  dry IoU {di:.3f}  mean {(fi + di) / 2:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="name used by predict.py, e.g. unet_dem_fold_nc")
    parser.add_argument("--cutoff", type=float, required=True, help="the model's cutoff from validation")
    parser.add_argument("--images", type=int, nargs="+", required=True)
    parser.add_argument("--score", action="store_true", help="print IoU before and after")
    args = parser.parse_args()

    for i in args.images:
        folder = DATA_DIR / f"image_{i}"
        with rasterio.open(pred_path(i, args.model)) as src:
            prob, profile, px = src.read(1), src.profile, abs(src.transform.a)
        with rasterio.open(folder / "dem.tif") as src:
            dem = src.read(1).astype(np.float32)
        with rasterio.open(folder / "image.tif") as src:
            has_data = src.read(4) > 0
        has_data &= prob >= 0
        base = (prob > args.cutoff) & has_data
        grown = clean_map(prob, dem, has_data, args.cutoff, px)
        # added pixels -> 1, removed -> 0, so other scripts using the cutoff see the cleaned map
        out = np.where(grown & ~base, 1.0, np.where(base & ~grown, 0.0, prob)).astype(np.float32)
        with rasterio.open(pred_path(i, f"{args.model}_grown"), "w", **profile) as dst:
            dst.write(out, 1)
        print(f"image_{i}: added {(grown & ~base).mean():.1%}, removed {(base & ~grown).mean():.1%}")
        if args.score:
            with rasterio.open(folder / "label.tif") as src:
                label = src.read(1).astype(np.int8)
            label[~has_data] = -1
            print("   before:", iou_line(base, label))
            print("   after: ", iou_line(grown, label))


if __name__ == "__main__":
    main()