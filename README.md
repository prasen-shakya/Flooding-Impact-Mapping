# Flooding Impact Mapping

Segments flood water in aerial storm imagery with a ResNet50 U-Net that takes RGB plus elevation (DEM),
then uses the flood map to find which buildings and roads are flooded.

## Setup

Python 3.10, TensorFlow 2.16.

```
pip install tensorflow numpy pandas matplotlib scipy rasterio requests pillow pyshp jupyter
```

`data/` and `outputs/` are not in git (they are too big); they are shared separately. The code expects:

```
data/image_<i>/image.tif    aerial photo, 4 bands (R, G, B, alpha), ~2 m per pixel
data/image_<i>/dem.tif      elevation in metres, same grid
data/image_<i>/label.tif    hand-drawn label: 1 = flood, 0 = dry, -1 = unknown
outputs/                    trained weights (*.weights.h5) and results (*_results.json)
```

Images 1-12 and 15-17 are Hurricane Harvey (TX), 13, 14 and 19-22 are Florence (NC), 18 is Ida (LA),
23-25 are the 2019 Arkansas flood, and 26-28 are EvaNet's Hurricane Matthew regions (NC).

## Reproducing the results

### 1. Train and score the model

Open `notebooks/folds/unet_dem_folds.ipynb` and run all cells. It trains on two regions and tests on the
third, so the score shows how the model does on a storm it has never seen. Pick the fold at the top:

```python
SPLIT_SET = "fold_nc"   # "fold_nc", "fold_texas" or "fold_arkansas"
```

Training: encoder frozen except `conv1`, Adam 1e-3, batch 4, 15 epochs, random flips and rotations, seed 0.
The epoch with the best validation loss is kept. The cutoff (0.3-0.7) is chosen on the validation images,
then the test images are scored with flood IoU, dry IoU and their mean over labeled pixels.

Writes `outputs/unet_dem_<fold>.weights.h5`, `outputs/unet_dem_<fold>_results.json` (scores per image) and
`outputs/pictures_unet_dem_<fold>/` (prediction vs. label for every test image).

Comparison runs, same splits and settings:
- `unet_rgb_folds.ipynb`: no elevation, RGB only (how much the DEM helps)
- `unet_dem_orig_folds.ipynb`: trained on only the original 12 images (how much our extra labels help)
- `unet_dem_2dem_folds.ipynb`: DEM given twice, in metres and scaled per image

### 2. Predict whole images

```
python scripts/predict.py outputs/unet_dem_fold_nc.weights.h5 --dem metres
```

Writes `data/image_<i>/pred_unet_dem_fold_nc.tif` (flood probability 0-1). The fold notebooks use
`--dem metres`; models from `notebooks/models/unet_dem.ipynb` use `--dem scaled`.

Optional clean-up with elevation:

```
python scripts/flood_grow.py unet_dem_fold_nc --cutoff 0.5 --images 13 14 19 20 21 22 --score
```

### 3. Flooded buildings and roads

```
python scripts/buildings.py                                                # download building footprints
python scripts/flooded_buildings.py                                        # buildings vs. hand-drawn labels
python scripts/flooded_buildings.py --model unet_dem_fold_nc --cutoff 0.5  # buildings vs. the model
python scripts/roads.py                                                    # download road files
```

Then open `notebooks/impact/flooded_buildings.ipynb` and `notebooks/impact/flooded_roads.ipynb`.

## Key files

### scripts/

| File | What it does |
|---|---|
| `dataset.py` | Loads images and cuts them into 256x256 tiles. `load_image(i)` reads RGB, DEM and label; `make_input` scales RGB to 0-1 and centers the DEM; `cut_tiles` slides the tile window; `get_tiles(images)` returns stacked `X, y`. `SPLITS` lists the images in each split. |
| `predict.py` | Runs a trained U-Net over whole images. `build_unet` rebuilds the model, `predict_image(i)` averages overlapping tile predictions, `save_prediction` writes the GeoTIFF. Reads the channel count (RGB / +DEM) from the weights file. |
| `flood_grow.py` | Cleans a predicted flood map with elevation: estimates the water level from confident flood (`water_level`), removes flood far above it and adds low ground connected to it (`clean_map`). |
| `evanet_data.py` | Loads EvaNet's Hurricane Matthew regions as extra training tiles (`get_region_tiles`). |
| `floodnet.py` | Loads FloodNet drone photos, shrunk to our pixel size, as an extra test or training set. |
| `buildings.py` | Finds the map squares (quadkeys) each image touches (`image_quadkeys`) and downloads Microsoft building footprints for them. |
| `flooded_buildings.py` | Marks each building flooded / not flooded / unknown. `flood_map(i, model, cutoff)` gives the hand-drawn or predicted flood map; `label_image` grows each footprint by 2 pixels and calls it flooded if at least 25% of it is water. |
| `roads.py` | Finds each image's counties with the Census geocoder (`image_counties`) and downloads TIGER/Line road files. `load_roads` returns the roads in a lon/lat box. |
| `acquisition/` | Getting new areas: `noaa_tiles.py` (NOAA storm photos), `get_elevation_data.py` and `dem_for_mosaic.py` (USGS 1 m DEM), `new_area.sh` (does both for one area). |
| `labeling/` | `draft_label.py` makes a rough label to correct by hand; `ann_to_label.py` turns the annotation tool's PNG into `label.tif`. |

### notebooks/

| Folder | Contents |
|---|---|
| `exploration/` | First look at the data, tiling checks, tile coordinates, FloodNet functions. |
| `models/` | Earlier models on the original split: RGB-only (`unet_pretrained`), RGB + DEM (`unet_dem`), EvaNet gravity loss (`unet_dem_eva*`), FloodNet training (`model_using_floodnet`, `unet_dem_floodnet`). |
| `folds/` | Leave-one-region-out experiments (section 1 above). |
| `impact/` | Buildings and roads on an image, and which of them are flooded, from the labels and from the model. |

### Model

U-Net with a ResNet50 encoder (ImageNet weights). The DEM is a 4th input channel: `conv1` gets an extra
input whose weights start at zero, so training starts from the RGB model. Loss is binary cross-entropy that
skips unknown (-1) pixels; `bce+gravity` adds EvaNet's elevation-based gravity loss.
