# Vaigai basin and Keezhadi LULC

Code for multi-scale cross-attention (MSCA) land-use / land-cover mapping and forecasting in the Vaigai basin and around Keezhadi, using Dynamic World labels.

## Vaigai basin pipeline (28-band Sentinel-2 / Sentinel-1 / terrain stack, Dynamic World labels)

|Step|Scripts|
|-|-|
|Sample tables|make\_year\_csv.py, legacy/make\_20xx\_csv.py, make\_reference\_points.py, check\_samples.py|
|Raster stacks|basin\_stack\_export.js, basin\_dw\_export.js (Earth Engine), merge28.py, add\_river\_band.py, check\_bands.py, make\_pyramid.py, cache\_pyramid.py|
|Patch cache|cache\_patches.py, dataset.py, check\_cache\_bands.py, config.py, utils\_geo.py|
|Models|msca.py (original multi-scale cross-attention), msca\_f.py, msca\_r.py, dl\_models.py (CNN, ViT, CrossViT, MSCA builder)|
|Training|train\_msca.py (--arch msca/cnn/vit/crossvit), train\_msca\_f.py, baselines.py, dl\_baselines.py|
|Prediction|predict\_msca.py, predict\_msca\_f.py, predict\_baselines.py, run\_year.ps1, temporal\_consensus.py|
|Validation|validate\_prediction.py, score\_reference.py, check\_labels\_vs\_dw.py, backtest\_all.py, hindcast\_suite.py|
|Window comparisons and figures|pick\_windows.py, grid\_compare.py, window\_panels.py, class\_window.py, class\_batch.py, batch\_windows.py, check\_windows.py, pick\_archetypes.py, make\_figures.py, make\_paper\_fig\_years.py, make\_sat\_png.py, make\_a4\_report.py, make\_pipeline\_fig.py|
|Context analysis (where each model looks)|basin\_context\_compare.py (basin), keezhadi\_compare.py (Keezhadi)|
|Forecast and encroachment|project\_lulc.py, camarkov.py, make\_camarkov\_map.py, predict\_future\_msca.py, encroachment\_2035.py|
|River corridor analysis (`river_corridor/`)|make\_mainstem.py, extract\_dem.py (main-stem line and SRTM DEM), floodplain\_encroachment.py (HAND flood belts and built-area growth), corridor\_change.py, channel\_width\_grid.js, channel\_width\_landsat.js, make\_reach\_js.py (Earth Engine channel-width export), calibrate\_channel\_width.py, channel\_width\_paper.py, plot\_channel\_width.py, make\_river\_fig.py|
|Figures (`figures/`)|make\_framework\_fig.py (framework diagram)|


## Typical order (basin)

1. Build the 28-band yearly stacks (Earth Engine export, then merge28.py, add\_river\_band.py)
2. cache\_patches.py
3. train\_msca.py (and --arch cnn)
4. predict\_msca.py per year, validate\_prediction.py
5. project\_lulc.py / predict\_future\_msca.py / encroachment\_2035.py for the forecast

Python 3.12, PyTorch with CUDA recommended. pip install -r requirements.txt

