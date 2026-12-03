"""Loads the 3 EvaNet regions (Hurricane Matthew 2016, NC) as training tiles, same format as dataset.py.

Source: EvaNet authors (https://github.com/MTSami/EvaNet). Files go in data/evanet_regions/Dataset/.
Channels in the files: 0-2 RGB, 3 elevation, 4-6 pre-flood RGB (dropped, our images have none).
"""
import numpy as np

from dataset import DATA_DIR, cut_tiles

REGIONS_DIR = DATA_DIR / "evanet_regions" / "Dataset"
REGIONS = [1, 2, 3]

# Elevations are in US feet (not documented), so convert to meters.
DEM_TO_METERS = 0.3048


def load_region(r):
    """Reads RGB (uint8), DEM in meters (float32) and label (int8, 1 / 0 / -1) for one region."""
    features = np.load(REGIONS_DIR / f"Region_{r}_Features7Channel.npy", allow_pickle=False, mmap_mode="r")
    label = np.load(REGIONS_DIR / f"Region_{r}_labels.npy", allow_pickle=False)

    rgb = np.asarray(features[..., :3]).round().clip(0, 255).astype(np.uint8)
    dem = np.asarray(features[..., 3], dtype=np.float32) * DEM_TO_METERS
    label = label.astype(np.int8)  #files mix float and int types

    assert set(np.unique(label)) <= {-1, 0, 1}, f"Region_{r}: unexpected label values"
    return rgb, dem, label


def make_input(rgb, dem):
    
    return np.dstack([rgb / 255, dem - dem.mean()]).astype(np.float32)


def get_region_tiles(regions=REGIONS, stride=128, max_unknown=1.0):
    """Loads each region, cuts it into 256 x 256 tiles and stacks them, like dataset.get_tiles()."""
    X, y = [], []
    for r in regions:
        rgb, dem, label = load_region(r)
        x_tiles, y_tiles = cut_tiles(make_input(rgb, dem), label, stride, max_unknown)
        X += x_tiles
        y += y_tiles
    return np.stack(X), np.stack(y)
