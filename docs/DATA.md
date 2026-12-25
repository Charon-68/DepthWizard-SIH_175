# The data

Nothing here is stored in the repository. Every file is downloaded from its publisher.

## GAMUS: photos with heights above ground

[GAMUS](https://huggingface.co/datasets/earthflow/GAMUS) (Xiong et al.) has 1024 × 1024 pixel tiles
of Washington DC, New York and Philadelphia. Every pixel has a colour, a height above ground and a
class. This project always uses the same version, `a3c0e2511f06`.

**One pixel is 0.25 m, not the 0.33 m that the paper gives.** Three checks agree:

- Neighbouring New York tiles are 256 m apart on the city's grid. With steps of 341 m, tiles that show
  a forest would lie on an airport, and most eastern tiles outside the city.
- Tennis courts have the right length at 0.25 m.
- Lane markings and city areas fit as well.

At 0.33 m, every photo from another source would be read at the wrong size.

**Things to know before you train on it**

- A height of -5 means "not measured". In our tiles only Washington DC has it.
- New York photos end in `_IMG.h5`, all others in `_RGB.h5`. A loader that knows only one of them
  silently skips a whole city.
- The official validation set has no New York tiles.
- Class numbers for buildings (3) and trees (6) mean the same everywhere. Some others change from city
  to city.
- In a few Washington tiles around the Capitol, the buildings were erased from the height map.
  `scripts/check_tiles.py` finds tiles where more than 40% of the building pixels are lower than 1 m.
  They are listed in `splits/bad_tiles.txt` and are never read.
- Trees differ between cities: the middle height is 12.5 m in Washington, 10.0 m in New York and only
  3.3 m in Philadelphia. That is partly the way the heights were made, not only the trees.

### Which tile is used for what

`splits/v2.json` lists every tile. `scripts/make_splits.py` made it and explains the rules.

| | Washington DC | New York | Philadelphia | Used for |
|---|---:|---:|---:|---|
| Training | 320 | 320 | 320 | learning |
| Validation | 20 | 20 | 20 | every choice |
| Final test | 50 | 50 | 50 | scored once, at the end |

- Tile numbers can be turned into places. No training tile touches a validation or test tile, not even
  at a corner. For Philadelphia the rows are only known roughly, so the distance there is larger.
- New York validation tiles come from a strip of official training tiles that is kept out of training.
- The 18 test tiles of the first version were scored several times, so they are not used again.

## Laser scenes: photos with heights above sea level

GAMUS has only three American cities, no hills and no heights above sea level. For those questions the
project uses open government data. Each scene is a photo, the surface and the ground measured by laser,
and the 30 m elevation model that anybody can download.

| | Switzerland | France |
|---|---|---|
| Publisher | swisstopo: SWISSIMAGE, swissSURFACE3D, swissALTI3D | IGN: BD ORTHO, LiDAR HD |
| Scenes | 60 of 1 km, pixels of 0.5 m | 24 of 600 m, pixels of 0.6 m |
| Landscapes | urban, sparse, hilly and forest, a quarter each | the same |
| Used for | 48 to learn, 12 to choose | final test only, scored once |

The elevation model has a slightly different zero level than the national laser heights. The difference
is at most about a metre. It is computed for each scene and written into its `scene.json`.

### SRTM, the second elevation model

The 30 m model above is Copernicus GLO-30. It is an input of this project, so agreeing with it proves
little. Each scene therefore also has `srtm.tif`: NASADEM, the radar heights of the Space Shuttle from
February 2000, reprocessed by NASA. It is not used as an input.

- It has the same 30 m cells as Copernicus, cut out without resampling, in whole metres above EGM96.
- Gaps in the radar data were filled by NASA with ASTER, ALOS PRISM and interpolation, not with
  Copernicus or TanDEM-X ([user guide](https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-public/documents/NASADEM_User_Guide_V13.pdf)).
  Which cells were filled is only published behind a login, so it is not known here.
- It shows the year 2000. Newer buildings and cut or grown forest are real differences, not errors.
- Its radar looks partly through the trees. In the Swiss forest scenes it is on average 1.4 m lower
  than Copernicus (from 6.6 m lower to 1.6 m higher), so it does not measure tree tops.
- Copernicus filled some of its own gaps with SRTM: 1.3% of the cells in the Swiss scenes, 17% in the
  worst one (Les Haudères). There the two models are not independent.

## Licences

| What | Licence | Credit |
|---|---|---|
| GAMUS | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Xiong et al., [paper](https://arxiv.org/abs/2305.14914) |
| Swiss data | [free use, source must be named](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices) | Source: Federal Office of Topography swisstopo |
| French data | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) | IGN |
| Copernicus DEM GLO-30 | free use, credit required | © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved |
| NASADEM (SRTM) | [no restrictions](https://earthdata.nasa.gov/earth-observation-data/data-use-policy) | NASA JPL (2020), [NASADEM Merged DEM Global 1 arc second V001](https://doi.org/10.5067/MEASURES/NASADEM/NASADEM_HGT.001), NASA LP DAAC |
| Depth Anything V2 **Small** | Apache 2.0, code and weights | Yang et al., [paper](https://arxiv.org/abs/2406.09414) |
| ResNet-34 weights (`resnet34.a1_in1k`) | Apache 2.0 | [timm](https://github.com/huggingface/pytorch-image-models) |
| Three.js | MIT | its authors |

The larger Depth Anything V2 models may not be used commercially, so they are not used here.
