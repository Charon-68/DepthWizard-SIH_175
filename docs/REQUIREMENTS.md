# What the problem statement asks, and where to see it

Source: problem 26175 on the [official portal](https://www.sih.gov.in/sih2026PS) (ISRO) and
[ISRO's answers to teams](https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026/issues/1).

| | Asked for | State | Here | Checked by |
|---|---|---|---|---|
| R1 | PNG or JPG without a place gives a relative surface model | done | `relative_height.tif`, without a unit. It becomes metres above ground only when you state the pixel size | `test_relative_heights_never_claim_metres` |
| R2 | GeoTIFF gives an absolute surface model in metres | done | `surface_with_buildings_and_trees.tif` and `surface_large_shapes_only.tif` | `tests/test_terrain.py`, scores in [RESULTS](TECHNICAL.md#results) |
| R3 | A standard geospatial format | done | GeoTIFF on the grid of the photo, 32-bit metres, empty value -9999, zero level written as tags | `test_every_pixel_gets_the_height_of_its_own_place` |
| R4 | PNG, JPG and TIFF | done | also 11 and 16 bit, extra bands, grey, transparent borders, turned grids, any coordinate system | `tests/test_photo.py`, `tests/test_pipeline.py` |
| R5 | A pretrained single-photo depth model | done | Depth Anything V2 Small, trained further on laser heights | [EXPERIMENTS.md](EXPERIMENTS.md) |
| R6 | From relative depth to absolute height | done | coarse elevation model (Copernicus is fetched, or your own SRTM or CartoDEM file) or measured points | `tests/test_terrain.py`, `tests/test_zero_levels.py` |
| R7 | The photo on a 3D mesh | done | Three.js, one file | `tests/test_viewer.py`, `viewer/test/` |
| R8 | First-person flight and any angle from the air | done | Fly, Orbit and Tour, by mouse, keyboard or touch | open any `view.html` |
| R9 | Heights and slopes | done | click for height, height above the ground nearby and slope. Measured line with profile. Colours by height or slope | `viewer/test/surface.test.mjs` |
| R10 | Upload, explore, check against a reference | done | page in the browser. RMSE, mean error, bias, correlation and a map of the differences, always next to the plain elevation model | `tests/test_app.py` |
| R11 | One application, source, documentation | done, model file not yet published | `sh start.sh`. Works without internet once installed | `start.sh`, [TECHNICAL.md](TECHNICAL.md) |
| more | A list of buildings with heights | done, a first look only | `buildings.geojson`, `buildings.csv`. [How often it is right](TECHNICAL.md#the-list-of-buildings) | `tests/test_buildings.py` |

## What the marks are for

| Marks | Criterion | Where |
|---|---|---|
| 50% | RMSE, mean error and correlation in urban, sparse, hilly and forested land | [Results](TECHNICAL.md#results), per landscape, against laser and against SRTM |
| 50% | Projection, fidelity, navigation, interface, stability, deployment | [The 3D view](TECHNICAL.md#the-3d-view) |

## Gaps

- **India is hardly measured.** We found no open laser survey of an Indian town or plain. What there is: single
  laser points from the ICESat-2 satellite. In Imphal the best model so far is worse than the elevation model alone on
  open ground and better on large roofs ([results](EXPERIMENTS.md#checks-with-laser-in-india)). 40 squares in Kerala and
  six stereo scenes around Joshimath are closed until the final test
  ([what the latter can and cannot show](DATA.md#india-a-stereo-test-around-joshimath)).
- **Real coarse sensors.** ISRO names pixels from 0.35 to 10 m. We reduced sharp photos to larger
  pixels, and there the photo helps down to 10 m ([table](EXPERIMENTS.md#how-coarse-may-the-pixels-be)). A real 2.5 m satellite has other colours, noise and shadows.
- **Not every angle.** The network learned from photos taken from straight above. A photo taken at an
  angle gives wrong heights, and the program does not notice.
- **Windows** is tried by a program only: on each change, a Windows computer at GitHub runs the start script, makes heights
  from all samples and one upload, and fetches every file. No person has used it on a real Windows computer yet.
- **There is no published model yet.** The final training and the final test are still to be done. Until
  then the start command needs `--model FILE`.
