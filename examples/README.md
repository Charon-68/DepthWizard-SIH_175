# Samples

Three places in Switzerland, each 500 x 500 m. They work without internet. None of them was used for
training. They belong to the validation scenes, on which settings were compared, so their scores are
not test results.

| Folder | Place | Shows |
|---|---|---|
| `town` | St. Gallen, old town and hillside | GeoTIFF to absolute heights, compared with laser heights |
| `valley` | Nesslau, forest and pasture | the same in the mountains |
| `picture` | La Chaux-de-Fonds | a plain JPG: relative heights without a unit |

| File | What it is | Source |
|---|---|---|
| `photo.tif`, `photo.jpg`, `small.jpg` | Aerial photos of 2020 and 2025, averaged to 0.5 m per pixel | SWISSIMAGE. Source: Federal Office of Topography swisstopo |
| `dem.tif` | Elevation model with cells of about 30 m | Copernicus DEM GLO-30, see below |
| `reference.tif` | Heights of 2024, measured with a laser from the air, averaged to 0.5 m | swissSURFACE3D Raster. Source: Federal Office of Topography swisstopo |

[Free geodata of swisstopo](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices)
may be reused when the source is named.

Copernicus DEM GLO-30: © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided
under COPERNICUS by the European Union and ESA; all rights reserved.

    python -m scripts.predict examples/town/photo.tif --dem examples/town/dem.tif --reference examples/town/reference.tif
