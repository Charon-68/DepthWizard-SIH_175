# Example: St. Gallen, Switzerland

500 x 500 m of the old town with its abbey, and the hillside behind it. No scene from this place was
used for training. It belongs to the validation scenes, on which settings were compared, so its
scores are not test results.

| File | What it is | Source |
|---|---|---|
| `photo.tif` | Aerial photo of 2025, 0.5 m per pixel | SWISSIMAGE. Source: Federal Office of Topography swisstopo |
| `dem.tif` | Elevation model with cells of about 30 m, to give the photo its absolute heights | Copernicus DEM GLO-30, see below |
| `reference.tif` | Heights measured with a laser from the air in 2024, to check the estimate | swissSURFACE3D Raster. Source: Federal Office of Topography swisstopo |

The photo and the laser heights were cut and averaged to 0.5 m from
[free geodata of swisstopo](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices),
which may be reused when the source is named.

Copernicus DEM GLO-30: © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided
under COPERNICUS by the European Union and ESA; all rights reserved.

    python -m scripts.predict examples/photo.tif --dem examples/dem.tif --reference examples/reference.tif
