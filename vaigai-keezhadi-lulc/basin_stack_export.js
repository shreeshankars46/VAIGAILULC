// Google Earth Engine Code Editor: 28-band stack for the whole Vaigai basin, one year, exported as tiles.
// Band layout and scaling are checked by check_bands.py:
//   1-10  S2 Jan-Apr  B2 B3 B4 B5 B6 B7 B8 B8A B11 B12        (reflectance x10000)
//   11-19 NDVI,NDBI,NDWI for Jan-Apr, Jun-Sep, Oct-Dec         (x10000)
//   20-22 NDVI p5, p95, amplitude (whole year)                 (x10000)
//   23-26 S1 VV,VH Jan-Apr, VV,VH Oct-Dec                      (dB x100)
//   27    elevation (m)    28 slope (degrees x100)
// Outside the basin every band is 0 (check_bands.py and the patch cache rely on that).
// Steps: 1) set YEAR and BASIN below  2) Run  3) Tasks tab: RUN every task (one per tile)
//        4) download the tiles from Drive into one folder  5) python merge28.py <folder> vaigai28_<YEAR> data\rasters28\vaigai_<YEAR>.tif
var YEAR = 2025;
var BASIN = ee.FeatureCollection('users/YOUR_USERNAME/vaigai_basin');   // <-- upload vaigai_basin.geojson (in this repo) as an Earth Engine asset (Assets > New > Shape files / GeoJSON) and put its path here
var CLOUD_PROB = 40, TILE_DEG = 0.20, CRS = 'EPSG:32644', SCALE = 10, FOLDER = 'vaigai28';

var aoi = BASIN.geometry();
var S2B = ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'];
var y = String(YEAR), y1 = String(YEAR + 1);

function s2(start, end) {                                               // s2cloudless-masked, bilinear, reflectance 0-1
  var c = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(aoi).filterDate(start, end);
  var p = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY').filterBounds(aoi).filterDate(start, end);
  var j = ee.Join.saveFirst('cp').apply({primary: c, secondary: p,
    condition: ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'})});
  return ee.ImageCollection(j).map(function (im) {
    var cp = ee.Image(im.get('cp')).select('probability');
    return im.select(S2B).resample('bilinear').divide(10000).updateMask(cp.lt(CLOUD_PROB));
  });
}
function idx(img) {
  return ee.Image.cat([img.normalizedDifference(['B8','B4']), img.normalizedDifference(['B11','B8']),
                       img.normalizedDifference(['B3','B8'])]).rename(['NDVI','NDBI','NDWI']);
}
var janApr = s2(y + '-01-01', y + '-05-01').median();
var junSep = s2(y + '-06-01', y + '-10-01').median();
var octDec = s2(y + '-10-01', y1 + '-01-01').median();
var ndviYear = s2(y + '-01-01', y1 + '-01-01').map(function (im) { return im.normalizedDifference(['B8','B4']).rename('NDVI'); });
var pct = ndviYear.reduce(ee.Reducer.percentile([5, 95]));
var p5 = pct.select('NDVI_p5'), p95 = pct.select('NDVI_p95');

function s1(start, end) {
  var c = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(aoi).filterDate(start, end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'));
  return c.select(['VV', 'VH']).median();
}
var s1a = s1(y + '-01-01', y + '-05-01'), s1b = s1(y + '-10-01', y1 + '-01-01');
var dem = ee.Image('USGS/SRTMGL1_003').resample('bilinear');

var stack = ee.Image.cat([
  janApr.select(S2B).multiply(10000),
  idx(janApr).multiply(10000), idx(junSep).multiply(10000), idx(octDec).multiply(10000),
  p5.multiply(10000), p95.multiply(10000), p95.subtract(p5).multiply(10000),
  s1a.select('VV').multiply(100), s1a.select('VH').multiply(100), s1b.select('VV').multiply(100), s1b.select('VH').multiply(100),
  dem.select('elevation'), ee.Terrain.slope(dem).multiply(100)
]).round().clip(aoi).unmask(0).toInt16();                               // masked / outside-basin pixels become 0

print('bands (must be 28):', stack.bandNames().size());
Map.centerObject(aoi, 8);
Map.addLayer(stack.select([2, 1, 0]), {min: 0, max: 3000}, 'RGB Jan-Apr ' + YEAR);

// ---- tiled export (a whole-basin export is too large for one task)
var b = aoi.bounds().coordinates().get(0);
b.evaluate(function (ring) {
  var xs = ring.map(function (p) { return p[0]; }), ys = ring.map(function (p) { return p[1]; });
  var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1_ = Math.max.apply(null, ys);
  var n = 0;
  for (var x = x0; x < x1; x += TILE_DEG) {
    for (var yy = y0; yy < y1_; yy += TILE_DEG) {
      var tile = ee.Geometry.Rectangle([x, yy, Math.min(x + TILE_DEG, x1), Math.min(yy + TILE_DEG, y1_)], null, false);
      var name = 'vaigai28_' + YEAR + '_' + n;
      Export.image.toDrive({image: stack, description: name, folder: FOLDER, fileNamePrefix: name, region: tile,
                            scale: SCALE, crs: CRS, fileFormat: 'GeoTIFF', maxPixels: 1e10});
      n++;
    }
  }
  print('tiles queued (some may be empty outside the basin; delete those tasks):', n);
});
