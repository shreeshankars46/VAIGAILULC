// Google Earth Engine Code Editor: Dynamic World label raster for the whole Vaigai basin, regrouped to your 7 classes.
// Label = most frequent Dynamic World class over the year, then regrouped:
//   DW 0 water->0 Water Bodies | 1 trees->1 Trees | 3 flooded vegetation->2 Flooded Vegetation | 4 crops->3 Crops
//   DW 6 built->4 Built Area | 7 bare->5 Bare Ground | 2 grass and 5 shrub&scrub->6 Rangeland | 8 snow/ice->masked (255)
// Outside the basin the value is 255 (basin_context_compare.py and class_window.py ignore 255).
// Steps: set YEAR and BASIN, Run, Tasks tab RUN each tile, download, then
//   python merge28.py <folder> dw<YEAR>_labels data\dw_<YEAR>.tif
var YEAR = 2025;
var BASIN = ee.FeatureCollection('users/YOUR_USERNAME/vaigai_basin');   // <-- upload vaigai_basin.geojson (in this repo) as an Earth Engine asset (Assets > New > Shape files / GeoJSON) and put its path here
var TILE_DEG = 0.40, CRS = 'EPSG:32644', SCALE = 10, FOLDER = 'vaigai_dw';
var aoi = BASIN.geometry();

var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(aoi)
  .filterDate(YEAR + '-01-01', (YEAR + 1) + '-01-01').select('label').mode();
var label = dw.remap([0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 6, 2, 3, 6, 4, 5, 255]).rename('label')
  .clip(aoi).unmask(255).toUint8();

Map.centerObject(aoi, 8);
Map.addLayer(label.updateMask(label.neq(255)), {min: 0, max: 6,
  palette: ['#1A5BAB', '#358221', '#87D19E', '#FFDB5C', '#ED022A', '#EDE9E4', '#C6AD8D']}, 'DW 7-class ' + YEAR);

var b = aoi.bounds().coordinates().get(0);
b.evaluate(function (ring) {
  var xs = ring.map(function (p) { return p[0]; }), ys = ring.map(function (p) { return p[1]; });
  var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
  var n = 0;
  for (var x = x0; x < x1; x += TILE_DEG) {
    for (var yy = y0; yy < y1; yy += TILE_DEG) {
      var tile = ee.Geometry.Rectangle([x, yy, Math.min(x + TILE_DEG, x1), Math.min(yy + TILE_DEG, y1)], null, false);
      var name = 'dw' + YEAR + '_labels_' + n;
      Export.image.toDrive({image: label, description: name, folder: FOLDER, fileNamePrefix: name, region: tile,
                            scale: SCALE, crs: CRS, fileFormat: 'GeoTIFF', maxPixels: 1e10});
      n++;
    }
  }
  print('tiles queued:', n);
});
