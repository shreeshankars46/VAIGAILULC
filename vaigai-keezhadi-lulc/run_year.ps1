# Usage:  .\run_year.ps1 2023 data/samples/train_raw_2023.csv data/samples/val_samples.csv
# Needs first: data/rasters28/vaigai_<year>.tif (merged 28-band stack), data/dw_<year>.tif (DW labels),
# and a raw train CSV + val CSV with a 'year' column.
param([int]$Y, [string]$TrainCsv, [string]$ValCsv)
$ErrorActionPreference = "Stop"
python make_year_csv.py --year $Y --train_csv $TrainCsv --val_csv $ValCsv
python cache_patches.py --train_csv data/samples/train_$Y.csv --val_csv data/samples/val_$Y.csv --raster_dir data/rasters28 --patch_size 32 --out_dir data/cache_$Y
python train_msca.py --train_cache data/cache_$Y/train_patches.npz --val_cache data/cache_$Y/val_patches.npz --epochs 30 --out checkpoints/msca_$Y.pt
python baselines.py --train_cache data/cache_$Y/train_patches.npz --val_cache data/cache_$Y/val_patches.npz --checkpoint checkpoints/msca_$Y.pt
python predict_msca.py --checkpoint checkpoints/msca_$Y.pt --raster data/rasters28/vaigai_$Y.tif --out outputs/map_${Y}_s8.tif --stride 8
python predict_baselines.py --train_cache data/cache_$Y/train_patches.npz --raster data/rasters28/vaigai_$Y.tif --out_prefix outputs/base_${Y}_s8 --stride 8
python make_figures.py --dw data/dw_$Y.tif --msca outputs/map_${Y}_s8.tif --svm outputs/base_${Y}_s8_svm.tif --rf outputs/base_${Y}_s8_rf.tif --train_cache data/cache_$Y/train_patches.npz --val_cache data/cache_$Y/val_patches.npz --checkpoint checkpoints/msca_$Y.pt --year $Y --out_dir C:\figs\$Y
