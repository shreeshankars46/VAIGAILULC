# Integrating Multi-Scale Cross-Attention Transformers with Remote Sensing to Forecast LULC-Driven Sustainability Threats at Ancient Heritage Sites

Code for mapping and forecasting land use / land cover (LULC) in the Vaigai basin (Tamil Nadu, India) and around the archaeological site of Keezhadi. A multi-scale cross-attention transformer (MSCA) is trained on Dynamic World labels, compared with SVM, random forest, CNN, ViT and CrossViT baselines, and then used to forecast LULC change and its effect on the river corridor and flood-prone ground.

This repository accompanies a manuscript that has been submitted for peer review. Citation details will be added here once it is published.

## What is in the repository

All code is in [`vaigai-keezhadi-lulc/`](vaigai-keezhadi-lulc/). Its own [README](vaigai-keezhadi-lulc/README.md) lists every script by step.

| Folder or file group | What it does |
|---|---|
| `vaigai-keezhadi-lulc/` (top level) | Earth Engine exports, 28-band stack building, patch cache, MSCA model and training, baselines, prediction, validation, hindcast, forecast, encroachment |
| `vaigai-keezhadi-lulc/river_corridor/` | Main-stem line and DEM, flood-prone belts (height above nearest drainage), built-area growth near the river, channel-width trends |
| `vaigai-keezhadi-lulc/figures/` | Script for the framework diagram |

## Method in short

1. **Inputs.** A 28-band yearly stack (Sentinel-2, Sentinel-1, terrain and a river-distance layer) built in Google Earth Engine. Labels come from Dynamic World (seven classes: water, trees, flooded vegetation, crops, built area, bare ground, rangeland).
2. **Model.** A 32 x 32 window is split into 4, 8 and 16 pixel patches. Each scale has self-attention, the scales exchange information by cross-scale attention, and the fused features predict the class of the centre pixel.
3. **Forecast.** Area demand per class comes from a constrained Theil-Sen trend (built area never shrinks, total area fixed, Monte-Carlo band). The MSCA transition model gives change probabilities, and cells are allocated until each class reaches its target area, year by year.
4. **Analysis.** Class-change matrix, built area against distance from the river, flood-belt encroachment and channel-width trends.

## Setup

Python 3.12 is recommended. A CUDA GPU is recommended for training.

```bash
git clone https://github.com/shreeshankars46/VAIGAILULC.git
cd VAIGAILULC/vaigai-keezhadi-lulc
pip install -r requirements.txt
```

## Typical run order (basin)

1. Upload `vaigai-keezhadi-lulc/vaigai_basin.geojson` (basin boundary) to Earth Engine as an asset and set the `BASIN` line in both export scripts to its path. Set `YEAR` in each script and run it once per year. Export the yearly stacks and Dynamic World labels with `basin_stack_export.js` and `basin_dw_export.js` (Earth Engine), then `merge28.py` and `add_river_band.py`.
2. `python cache_patches.py` to build the patch cache.
3. `python train_msca.py --epochs 60 --batch_size 128 --out checkpoints/msca_vaigai.pt`
4. `python predict_msca.py` for each year, then `python validate_prediction.py`.
5. Forecast: `python predict_future_msca.py`, then `python encroachment_2035.py`.
6. River corridor analysis: see the scripts in `river_corridor/`.

Each script prints its options with `--help`. Several script headers show the folder layout they expect (`data/`, `outputs/`, `checkpoints/`).

## Data

The repository holds code only, not rasters or model weights. The inputs are public:

- Sentinel-2 and Sentinel-1 imagery and the SRTM DEM, through Google Earth Engine.
- Dynamic World land cover labels (Brown et al., 2022, *Scientific Data*).
- The Vaigai main-stem line used for the river analysis is in `river_corridor/vaigai_mainstem.geojson`.

The Earth Engine scripts export the stacks and labels. Output maps and checkpoints are written to `outputs/` and `checkpoints/`, which are not tracked (see `.gitignore`).

## Citation

Manuscript under review. Please check back for the citation, and use the Zenodo DOI of the release you used once it is listed.

## Licence

To be added.
