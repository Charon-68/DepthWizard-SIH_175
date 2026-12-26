# Samples

Two places in India and three in Switzerland, each 500 x 500 m. They work without internet. None of
them was used for training. The Swiss ones belong to the validation scenes, on which settings were
compared, so their scores are not test results. For the Indian ones no measured heights were found:
they show what comes out, not how accurate it is.

| Folder | Place | Shows |
|---|---|---|
| `imphal` | Imphal, Manipur: houses, ponds, open fields | GeoTIFF to absolute heights in an Indian city |
| `hillside` | Toribari, Manipur: forest, terraces, a stream bed | the same in Indian hills |
| `town` | St. Gallen, old town and hillside | GeoTIFF to absolute heights, compared with laser heights |
| `valley` | Nesslau, forest and pasture | the same in the mountains |
| `picture` | La Chaux-de-Fonds | a plain JPG: relative heights without a unit |

| File | What it is | Source |
|---|---|---|
| `photo.tif`, `small.jpg` in `imphal` and `hillside` | Drone photos of August 2025 and December 2020, cut out and averaged to 0.5 m per pixel | OpenAerialMap, see below |
| `photo.tif`, `photo.jpg`, `small.jpg` in the others | Aerial photos of 2020 and 2025, averaged to 0.5 m per pixel | SWISSIMAGE. Source: Federal Office of Topography swisstopo |
| `dem.tif` | Elevation model with cells of about 30 m | Copernicus DEM GLO-30, see below |
| `reference.tif` | Heights of 2024, measured with a laser from the air, averaged to 0.5 m | swissSURFACE3D Raster. Source: Federal Office of Topography swisstopo |

The Indian photos are "lamphelpat" and "Toribari" on [OpenAerialMap](https://openaerialmap.org), both
by the provider listed there as "JM", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changed: cut out, made coarser, saved as JPEG.

[Free geodata of swisstopo](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices)
may be reused when the source is named.

Copernicus DEM GLO-30: © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided
under COPERNICUS by the European Union and ESA; all rights reserved.

    python -m scripts.predict examples/town/photo.tif --dem examples/town/dem.tif --reference examples/town/reference.tif
