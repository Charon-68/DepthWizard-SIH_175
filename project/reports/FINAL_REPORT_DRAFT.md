# DepthWizard v2: report

DRAFT, updated 27 December 2026. Places marked @@ wait for the final model and its test. All other numbers are measured, with S4 on
validation scenes if nothing else is said.

## 1. Verdict

The program does what the statement asks: one photo in, absolute heights as a GeoTIFF and an interactive 3D scene out, offline, on an
ordinary laptop. On Swiss validation scenes its surface is closer to laser than the elevation model it starts from, in all four landscapes (6.49
against 7.85 m RMSE). It is farther from SRTM (5.60 against 4.28 m), and in the two Indian places measured so far it is worse on open
ground. @@FINAL: result of the final test, whatever it is@@

## 2. Before and after

| | Before (version 1) | Now (S4) | Final |
|---|---|---|---|
| Heights as a file | none | GeoTIFF, two versions, GLB, list of buildings | the same |
| Absolute heights | none | above sea level, zero levels converted | the same |
| 3D view | a GIF circling outside | orbit, first-person flight, tour, measuring, comparing | the same |
| RMSE against laser, 12 validation scenes (elevation model alone: 7.85 m) | 7.99 m | **6.49 m** | @@ |
| RMSE above ground, 60 American validation tiles | 5.65 m | **4.29 m** | @@ |
| Things of 20 m and taller, Swiss scenes | not measured | 7.0 m too low | @@ |
| 24 French, 6 Indian scenes, 40 Kerala squares, 150 American tiles | not run | not run | @@ |
| Tests | missed 4 of 9 planted mistakes | 560 tests, catch 35 of 35 | @@ |

## 3. Findings

"Before" is commit `a1e5c9f`. CONFIRMED means it was seen happening, twice. Files and lines are from that commit.

### Critical

| # | Finding | How to see it | Cause | Status |
|---|---|---|---|---|
| C1 | A photo gives no height map, only a GIF. The statement asks for a DSM in a geospatial format | `scripts.flythrough --photo x.jpg` writes one GIF | `scripts/flythrough.py` never saves the heights | Fixed: `scripts/predict.py`, `src/pipeline.py`. GeoTIFF out, tests in `test_pipeline.py`, `test_predict.py` |
| C2 | No absolute heights. A GeoTIFF is read as a plain picture and its coordinates are dropped | give it a GeoTIFF | no code for coordinates | Fixed: `src/terrain.py` joins the Copernicus model and the network, `test_terrain.py` |
| C3 | The camera only circles outside the photo. The statement asks for first-person flight | 0 of 360 camera positions are over the photo | `src/flythrough.py`, `orbit` | Fixed: `viewer/`, Three.js |
| C4 | Things far away change a height: a bright patch 700 pixels away lifts ground in PHL_6303 from 0.35 to 20.5 m | paint a patch in one corner, compare the other | GroupNorm averages over the whole photo, `src/model.py` | Fixed: BatchNorm in the new decoder, and fixed windows. Test in `test_networks.py` |
| C5 | A 12-megapixel photo runs out of memory (seen with a memory cap) | any phone photo | the whole photo goes through the network at once | Fixed: windows of 518 pixels, `src/height_model.py` |
| C6 | Files with 11, 16 or 32 bits per pixel are read as black or white. ISRO's satellite photos have 11 bits | an 11-bit GeoTIFF | Pillow cuts the values, `scripts/flythrough.py` | Fixed: `src/photo.py`, `test_photo.py` |

### High

| # | Finding | How to see it | Cause | Status |
|---|---|---|---|---|
| H1 | The pixel size is wrong: GAMUS tiles have 0.25 m, not 0.33 m. Every view was a third too wide, and photos of known scale were read at the wrong size | tennis courts, city areas, New York's grid of tiles, see `docs/DATA.md` | the paper's number was copied | Fixed: `src/gamus_dataset.py` |
| H2 | Tall things are far too low: 12 m too low at 20 to 30 m, 17 m at 30 to 50 m | error by true height | rare in training, and a loss that rewards the middle guess | Partly fixed: 7 m too low on Swiss scenes with S4. With the new data 5.3 m (C1). Height steps instead of one number did not help (C5: 5.4 m). @@ |
| H3 | A darker photo gets other heights: brightness × 0.7 adds 2.5 m to the error | darken a tile | training never varied the colours | Fixed: recolouring in `src/crops.py` |
| H4 | The published comparison was too kind. "Average of the true class" used one number for all cities. With one per city it gets 5.50 m, better than the old model's 5.97 m. The win in Philadelphia (2.95 against 3.73) turns into a loss (2.95 against 2.17) | `scripts.evaluate` | weak baseline | Fixed: four guesses are printed |
| H5 | 18 test tiles are too few: the range that holds 95% of the redraws is 3.9 to 6.4 m | redraw the tiles | small test | Fixed: 150 new test tiles, ranges printed |
| H6 | Validation and test tiles touch training tiles | DC_02_26 (val) and DC_03_26 (test) | splits ignore places | Fixed: `scripts/make_splits.py`, `test_splits.py` |
| H7 | Buildings are erased from the heights around the Capitol (DC_44_37: 92% of building pixels under 1 m) | look at the tile | error in GAMUS | Fixed: `scripts/check_tiles.py`, tiles never read |
| H8 | The README's first block fails: `main` has none of the scripts | clone and follow it | the work was never merged | Fixed: `main` equals `depthwizard/v2` |
| H9 | A quick training check overwrites the trained model | `scripts.train --steps 200` | one fixed output file | Fixed: a finished run is never overwritten |
| H10 | Photos with a transparent border: the border becomes terrain and spoils its neighbours | PNG with transparency | alpha is dropped | Fixed: `src/photo.py`, `src/pipeline.py` |
| H11 | Phone photos lie on their side | EXIF rotation | ignored | Fixed: `src/photo.py` |
| H12 | Estimated buildings look melted: 1,594 steps above 1.5 m, against 213,187 in the laser map of the same tile | NYC_18254 | blurred estimates drawn as they are | Fixed in the picture only: walls are drawn as one upright step, the numbers stay as they are. The heights themselves are still soft at edges |
| H13 | Small photos put the camera inside trees | a 200-pixel photo | altitude ignored the terrain | Fixed: `orbit` in `src/flythrough.py` |
| H14 | There is no LICENSE file, so nobody may legally reuse the code | `ls` | missing | Decided by Shourya on 26 December: no licence |

### Medium and low

| # | Finding | Status |
|---|---|---|
| M1 | Training cannot be resumed | Fixed, with a test that a stopped run gives the same weights |
| M2 | The best checkpoint is chosen by a noisy score | Fixed: the running average of the weights is kept, nothing is chosen |
| M3 | The top picture shows laser heights under "photo in, heights out" | Fixed: the README shows estimated heights, says so, and gives their error |
| M4 | Laser needles up to 159 m in three Philadelphia tiles | Reduced: the training loss limits them |
| M5 | Bad arguments and broken files end in long error listings | Fixed: one sentence each, tests in `test_predict.py`, `test_flythrough_command.py` |
| M6 | A PostScript file named `.jpg` starts Ghostscript | Fixed: only listed formats are opened |
| M7 | HDF5 files can point at other local files | Fixed: such files are refused |
| M8 | Dependencies are not pinned | Fixed: exact versions |
| M9 | Eleven dead or repeated scripts | Fixed: one command replaces the five that show tiles |
| M10 | Tests missed 4 of 9 planted mistakes | Fixed: 35 mistakes were planted on 27 December. 5 got past at first, each has a test now, and all 35 are caught (`experiments/logs/mistakes_*.txt`) |
| M11 | Windows: the start script never ran. 15 tests failed there (a signal that Windows lacks), and asking whether a program is alive would have ended it | Fixed, tested on GitHub's Windows computers on each change |
| M12 | `start.sh` took Python 3.15, for which some libraries do not exist yet | Fixed: takes 3.11 to 3.14 |
| M13 | The photo was ignored above 3 m per pixel, a guess that cost 1.0 m at 5 m pixels | Fixed: used down to 10 m, `docs/EXPERIMENTS.md` |
| M14 | A training run that had died was trained to the end and scored (C4) | Fixed: it stops with a message |
| M15 | Strips of invented heights in 962 of 2,178 Philadelphia tiles | Found by `scripts/check_strips.py`. Left out of the final training only |
| L1 | HEIC photos cannot be read | Open: a clear message tells you to export a JPG |
| L2 | A photo that is not from above gets heights anyway | Open: the page and the README say so. There is no detector |

## 4. Experiments

All in `docs/EXPERIMENTS.md`, also what failed. In short:

- What the training is worth: the same network untouched gives 7.66 m against laser, colours alone 7.74, S4 6.49, the elevation model alone 7.85.
- Swiss scenes in training helped by 0.41 m. A wide loss, half precision on the Mac and stronger detail did not help and were dropped.
- Four networks with the same time: the largest won by the rule written before (6.81 against 7.12 m for the smallest, 4.4%), but only
  after its first run had failed and was repeated with a lower learning rate. It is 13 times larger and 9 times slower.
- Coarse photos: the photo helps down to 10 m pixels, 0.2 m there against 1.4 m at 0.5 m.
- List of buildings: 82% of its entries are buildings, it finds 68% of them, heights 1.8 m off on average (60 American tiles).
- Height steps, ground/building/tree, lean and sharpness together (C5): 1.1% better, kept by the rule, may be chance. Tall things stay 5 m too low.
- @@FINAL: C5b, the repeats, C10, C11

## 5. Requirements

Each line of the statement with file and test: `docs/REQUIREMENTS.md`. Open there: a published model, a person on Windows, more of India, a photo from a real coarse sensor.

## 6. Research that changed a decision

| Source | What it changed |
|---|---|
| [Official statement 26175](https://www.sih.gov.in/sih2026PS) and [ISRO's answers](https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026/issues/1) | Half the marks are for absolute heights on four landscapes. GAMUS alone cannot show that, so laser scenes from Switzerland and France were added |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | The Small model is Apache 2.0 and trains in 8 GB. Base and Large are for non-commercial use only and were left out |
| [GAMUS](https://arxiv.org/abs/2305.14914) and its [discussion 3](https://huggingface.co/datasets/earthflow/GAMUS/discussions/3) | Checking the pixel size, which turned out wrong |
| [Depth2Elevation](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.174062896.67956048/v1) | Published GAMUS errors (RMSE 3.5 to 7.3 m) show what a full training on a GPU reaches. They are not comparable: other tiles, all the data |
| Rival projects, for example [amogh-hub/depthwizard](https://github.com/amogh-hub/depthwizard) and [amey-bauchkar/DepthWizard](https://github.com/amey-bauchkar/DepthWizard) | Some hardly beat the plain elevation model, so that comparison is now always printed |
| [three.js](https://github.com/mrdoob/three.js) (MIT) | An interactive view in one offline file instead of a GIF |

## 7. Leave these alone

- The projection in `src/flythrough.py`: a 20 m box lands within one pixel of the hand calculation.
- The scoring: an independent version in plain NumPy gives the same numbers, and results repeat.
- The masks: pixels without a measurement never count.
- Simple guesses printed next to the model.

## 8. Not tested

- Colab: the notebook ran on a tiny sample only. Training itself ran on the A40 cards of the Prajna cluster.
- Windows with a person in front of it. GitHub's Windows computers start it, make heights and fetch all files on each change.
- India with a laser survey: none is open. Single points of the laser satellite ICESat-2 were used instead.
- A photo from a real sensor with 2.5 to 10 m pixels, with laser heights.
- The GLB model in Blender and PowerPoint. It was opened with the glTF reader of three.js.
- How often the landing tool and the water view are right.
- A phone with a touch screen. Only the narrow page was looked at.

## 9. Demo and questions

`DEMO_SCRIPT.md`: three minutes, backup plan, ten hard questions. Slides: `slides/DepthWizard_slides_DRAFT.pptx`, six pages, with notes that say
which numbers to replace.

## 10. Needs Shourya

1. Yes or no to publishing the final model, after the final test.
2. Team name, ID and theme for the first slide, and this year's official template if one is required.
3. One try on a real Windows computer: download, double click on `start.bat`, one sample.
4. Voice and recording of the demo video.
