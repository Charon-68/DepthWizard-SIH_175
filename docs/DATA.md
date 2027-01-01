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
- In Philadelphia, strips of 7 to 25 m along the edges of the survey's pieces were not measured but drawn as
  straight lines. 962 of the 2,178 training tiles have one or more, 3% of all their pixels.
  `scripts/check_strips.py` finds them, `splits/bad_strips.txt` lists them. Washington and New York have none. 11 of the
  20 Philadelphia validation tiles have one too. They are scored as they are, so every model has a little error
  there that is not its own.
- Trees differ between cities: the middle height is 12.5 m in Washington, 10.0 m in New York and only
  3.3 m in Philadelphia. That is partly the way the heights were made, not only the trees.

### Which tile is used for what

`splits/v2.json` lists every tile. `scripts/make_splits.py` made it and explains the rules.

| | Washington DC | New York | Philadelphia | Used for |
|---|---:|---:|---:|---|
| Training | 318 | 320 | 319 | learning |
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

## India: a stereo test around Joshimath

Six scenes of 1 km in Chamoli, Uttarakhand (`splits/scenes_in.json`), only for a final test that is
scored once. They were chosen by looking at the photo and at the quality of the surface. No height
of ours was computed for the choice.

- **Photo**: WorldView-3, 10 February 2021, 0.39 m, from
  [OpenAerialMap](https://api.openaerialmap.org/meta?bbox=79.47,30.41,79.68,30.64). We average it to
  0.5 m.
- **Surface**: 2 m cells computed from satellite photos of 10 and 11 February 2021 by
  [Shean et al.](https://doi.org/10.5281/zenodo.4558692), above the WGS 84 ellipsoid. We keep its
  cells and heights as they are.

```
python -m scripts.fetch_india                             # 53 MB into data/scenes_in, about 5 minutes
python -m scripts.evaluate_india runs/v2/model.safetensors    # once
```

| Scene | Centre (N, E) | Shows | Surface lies from photo | Surface minus Copernicus | Copernicus wrong |
|---|---|---|---:|---:|---:|
| `in_urban_joshimath` | 30.5567, 79.5622 | the town | 5.6 m east, 3.1 m south | +2.9 m | 0% |
| `in_sparse_karchi` | 30.4836, 79.6081 | village, terraces, grass | 6.7 m east, 2.3 m south | +5.1 m | 0% |
| `in_sparse_rini` | 30.4842, 79.6475 | village, terraces, trees | 5.6 m east, 3.9 m south | +3.7 m | 15% |
| `in_sparse_dumgri` | 30.5133, 79.5159 | scattered houses, terraces | 3.4 m east, 1.7 m south | +2.8 m | 0% |
| `in_forest_south_of_rini` | 30.4750, 79.6461 | forest on a slope of 40° | 6.8 m east, 5.9 m south | +3.2 m | 15% |
| `in_hilly_north_of_tapoban` | 30.5174, 79.6420 | open slope of 38° | 8.1 m east, 1.0 m south | +6.1 m | 11% |

**What to know before you trust a score**

- **It is stereo, not laser.** The surface has errors of its own. Its authors warn of forest, steep
  slopes and rivers. Where several image pairs overlap they differ by 0.5 to 0.9 m (median), in the
  forest scene by 1.8 m, and by more than 6.8 m in a tenth of its cells. Joshimath and Dumgri come
  from a single pair, so nothing is known about the spread there.
- **It is not independent of Copernicus at large scale.** It was fitted to an older surface that goes
  back to Copernicus, which is our input. It can judge houses, trees and terraces, but not whether a
  whole hill has the right height.
- **It lies about 4 m too high.** Laser points of one ICESat-2 pass put it 3.8 m too high.
  Above Copernicus it is 2.8 to 6.1 m (median of each scene), above SRTM 0.7 to 7.1 m. The scores
  therefore also give the error without the steady difference.
- **Photo and surface do not lie on each other.** Things in the photo are 4 to 9 m further
  west-northwest, most in forest and on steep slopes. Probably it was taken at an angle and laid out
  with another elevation model. Measured by comparing the photo's brightness with the sunlit surface, and checked by
  eye on trees, a hall and a boulder: sure to about 2 m to the east and 4 m to the north. In
  Joshimath all 16 parts of the scene agree, on the open slope only 3 are clear. Against Copernicus
  the surface itself is off sideways by 1 to 4 m in the four scenes with villages and houses, so a
  part of the shift may be its own. Nothing is corrected in the files. The scoring script gives the
  result as published, and separately after moving the photo by the measured shift.
- **Copernicus has large errors here.** In three scenes, 11 to 15% of its cells are more than 10 m
  away from both the stereo surface and SRTM, on the same side ("Copernicus wrong" above), some by
  40 to 60 m. Our
  heights start from Copernicus, so they carry these errors, and there they hide what the photo adds.
- Six scenes of one valley on one winter day do not stand for India: no plains, no city, no monsoon.

The path of the disaster of 7 February 2021 (the river beds) is not in any scene.

## More training data, for the cluster

The commands below exist and were tried on a few real files. **The full sets have not been downloaded
and no model has learned from them yet.** Each command writes the same kind of tile as GAMUS, so one reader
serves all, and each can be stopped and started again.

| Source | Tiles named | Command | Download | Training | Validation |
|---|---|---|---:|---|---|
| Satellite photos, Overhead Geopose (US3D) | `ARG_ JAX_ OMA_ ATL_` | `python -m scripts.fetch_satellite` | 43 GB | Buenos Aires, Jacksonville, Omaha | 60 photos of Atlanta |
| GeoNRW, Germany | `NRW_` | `python -m scripts.fetch_geonrw --download` | 32 GB | 2,500 tiles | 20 tiles of Düsseldorf, Herne and Neuss |
| 300 more Swiss scenes | `CH_` | `python -m scripts.fetch_scenes --list splits/scenes_ch_more.json`, then `python -m scripts.scenes_to_tiles` | about 3.3 GB | all | none |

**Satellite photos**

- **Tall things lean**, because the satellites looked from the side. The set gives the amount and the
  direction for each photo, and the tiles keep both. In three photos the walls
  were clear enough to check the direction: heights grow the opposite way to the angle in the files.
- **The heights are drawn into the leaning photo**, so a roof has its height where the roof is seen, not
  where the house stands.
- **The pixel sizes are estimates.** The copy that can be downloaded without an account leaves them out.
  They are worked out from the lean and the orbit of the satellite: 0.31 to 0.40 m for WorldView-3, and
  0.46 to 0.6 m for Atlanta. With the table of the original set, `--sizes` uses the true ones.
- Most places appear in several photos. So a whole city is held out, not single photos.

**GeoNRW** gives heights above the sea. The ground under houses and trees is worked out from the open ground
around them, up to about 50 m away. Deeper inside a forest the height stays unknown. This makes its
heights less exact than the others. Its class "residential" covers houses and gardens together, so tall pixels there
get no class.

**Swiss scenes.** Random squares, not chosen by eye, each at least 3 km from every validation scene. Photo and
laser are at most two years apart.

## DFC2023: buildings in New Delhi

Track 2 of the [2023 IEEE GRSS Data Fusion Contest](https://doi.org/10.21227/mrnt-8w27), fetched by hand with a free account. 1,773 satellite photos
(SuperView-1 and Gaofen-2, 512 pixels of 0.5 m) with heights from pairs of photos. 131 show New Delhi.

- **Only buildings have heights.** Trees are given as 0 m, like the ground. So `scripts/dfc_to_tiles.py` stores every zero as unknown.
- The edges of buildings are smeared over a pixel or two, so the outer metre counts as unknown too.
- Two photos of the airport say 90 and 183 m. In New Delhi everything above 60 m counts as unknown.
- New York is left out, because the same streets may be among the GAMUS test tiles.

## Hong Kong: towers

Laser surface and ground at 0.5 m (Civil Engineering and Development Department, winter 2019/20) and photos at 0.2 m (Lands Department, January 2019), from the
[CSDI portal](https://portal.csdi.gov.hk/geoportal/?datasetId=cedd_rcd_1629267205233_87895). `scripts/hongkong_to_tiles.py` makes one tile of 750 x 600 m from each laser sheet.

- The sea was not measured and counts as unknown.
- The photos are not corrected for the height of buildings, so very tall towers lie beside their true place. Sheets where that is 0.08 m or more for each metre of height are left out.
- No network that learned from Hong Kong is published.

## Licences

| What | Licence | Credit |
|---|---|---|
| GAMUS | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Xiong et al., [paper](https://arxiv.org/abs/2305.14914) |
| Overhead Geopose (US3D) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the photos of Atlanta CC BY-SA | Christie et al., [paper](https://arxiv.org/abs/2007.00729). Photos: Maxar |
| GeoNRW | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Baier et al., [data](https://doi.org/10.21227/s5xq-b822). Photos and heights: Geobasis NRW |
| DFC2023, track 2 | CC BY by the [help of IEEE DataPort](http://ieee-dataport.org/faq). Its own page names no licence | 2023 IEEE GRSS Data Fusion Contest, and Huang et al. 2022, Urban Building Classification (UBC). Thanks to the IEEE GRSS Image Analysis and Data Fusion Technical Committee, Aerospace Information Research Institute, Chinese Academy of Sciences, Universität der Bundeswehr München, and GEOVIS Earth Technology Co., Ltd. |
| Swiss data | [free use, source must be named](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices) | Source: Federal Office of Topography swisstopo |
| Hong Kong | [free use, also commercial](https://data.gov.hk/en/terms-and-conditions), source must be named, the user covers the government's costs if the use breaks someone's rights | The Government of the Hong Kong Special Administrative Region: Civil Engineering and Development Department, Lands Department |
| French data | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) | IGN |
| Copernicus DEM GLO-30 | free use, credit required | © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved |
| Photo of Joshimath | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): **not commercial, not shipped with this project** | © 2021 Maxar Technologies, Open Data Program, from OpenAerialMap |
| Stereo surface of Joshimath | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): **not commercial, not shipped with this project** | Shean et al. (2021), [Chamoli Post-event 2-m DEM Composite](https://doi.org/10.5281/zenodo.4558692), and [their paper](https://doi.org/10.1126/science.abh4455); Pléiades © CNES 2021 and Airbus DS |
| NASADEM (SRTM) | [no restrictions](https://earthdata.nasa.gov/earth-observation-data/data-use-policy) | NASA JPL (2020), [NASADEM Merged DEM Global 1 arc second V001](https://doi.org/10.5067/MEASURES/NASADEM/NASADEM_HGT.001), NASA LP DAAC |
| Depth Anything V2 **Small** | Apache 2.0, code and weights | Yang et al., [paper](https://arxiv.org/abs/2406.09414) |
| Depth Anything V1 **Base** | Apache 2.0, code and weights | Yang et al., [paper](https://arxiv.org/abs/2401.10891) |
| Depth Anything 3 **Base** and **Mono-Large** | Apache 2.0, code and weights | Lin et al., [paper](https://arxiv.org/abs/2511.10647). `src/da3.py` is our own code after theirs |
| ResNet-34 weights (`resnet34.a1_in1k`) | Apache 2.0 | [timm](https://github.com/huggingface/pytorch-image-models) |
| Three.js | MIT | its authors |

The larger Depth Anything V2 models may not be used commercially, so they are not used here.
