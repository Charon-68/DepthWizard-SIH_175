# Plan for version 2

Goal: turn a small height model with a GIF into what problem statement SIH26175 asks for, and
measure every step. Sources: the [official statement](https://www.sih.gov.in/sih2026PS) (ISRO,
26175) and [ISRO's answers to teams](https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026/issues/1).

## What is asked, and where version 1 stands

| # | Requirement | Version 1 | Item below |
|---|---|---|---|
| R1 | PNG or JPG in, relative surface heights out | Draws a GIF, saves no heights | C2 |
| R2 | GeoTIFF in, absolute surface heights in metres out, matching SRTM or Copernicus | Missing | C3 |
| R3 | Output in a standard geospatial format | Missing | C3 |
| R4 | Works from 0.35 m to 10 m per pixel. The final images are Cartosat-2S at 0.6 m | Trained at 0.33 m only | B2, C3 |
| R5 | RMSE, MAE and correlation on urban, sparse, hilly and forested land | Three flat US cities, no correlation | A1, A2 |
| R6 | Pretrained depth model (any method is allowed) | Trained from scratch on 40 tiles | B1 |
| R7 | Scale from a coarse elevation model or control points | Missing | C3 |
| R8 | Photo on a 3D mesh in Unity, Three.js or Babylon.js, first-person flight | Pre-rendered GIF | D1 |
| R9 | Read heights and slopes in the 3D view | Missing | D1 |
| R10 | Upload an image and compare with reference heights in the interface | Missing | D2 |
| R11 | Runs on its own machine (a local web app counts) | Commands only, and training first | C1, D2 |

Half of the marks are for accuracy of the absolute heights, half for the 3D view.

## Items

Scores run from 1 to 5. Impact and fit: 5 is best. Effort and risk: 5 is worst.

| Item | Impact | Effort | Risk | Fit |
|---|---|---|---|---|
| A1 New splits, scores with uncertainty | 5 | 2 | 1 | 5 |
| A2 Open lidar scenes from Switzerland and France | 5 | 3 | 3 | 5 |
| A3 Fix the audit's confirmed bugs | 4 | 3 | 1 | 4 |
| B1 Pretrained network, 24 times more tiles | 5 | 3 | 3 | 5 |
| B2 One ground scale, blur and colour changes in training | 4 | 2 | 2 | 5 |
| B3 Loss and sampling for tall things | 3 | 1 | 2 | 4 |
| C1 One command from a clean clone, no training | 5 | 2 | 2 | 5 |
| C2 Read any photo, refuse bad input clearly | 4 | 3 | 1 | 5 |
| C3 Absolute heights from a coarse elevation model | 5 | 3 | 3 | 5 |
| D1 Interactive 3D view in one file | 5 | 4 | 2 | 5 |
| D2 Local web app: upload, fly, validate | 5 | 3 | 2 | 5 |

Not chosen: predicted uncertainty (no marks, and very tall buildings stay badly covered in the
published work), a class-prediction branch (published results go both ways), height bins (gains
do not carry over between datasets), game engines (a gigabyte to install), and larger backbones
(their weights forbid commercial use).

### A. Measure first

**A1. Splits and scores.** GAMUS has no New York validation tiles, and almost every DC test tile
touches a training tile. Goal: honest numbers with an uncertainty range. Files:
`scripts/make_splits.py`, `splits/v2.json`, `src/scores.py`. Test: no training tile touches a
validation or test tile. Success: 150 test tiles that no earlier model used. Undo: revert.

**A2. Landscapes.** GAMUS has no hills, no countryside and no coordinates. Goal: score absolute
heights on all four landscapes. Swiss scenes are for training and validation. French scenes are
the final test and are never used for a choice. Files: `scripts/fetch_scenes.py`, `splits/scenes_*.json`.
Success: at least 20 French scenes, each looked at for alignment. Undo: train on GAMUS only.

**A3. Bugs.** Each confirmed problem gets a failing test, then the smallest fix.

### B. Model

Baseline for every experiment: Depth Anything V2 Small, 252-pixel crops of 0.5 m, 2,500 steps,
the default settings of `scripts/train.py`, seed 0. The judge is RMSE on the 60 validation tiles,
compared tile by tile. A change is kept if the 95% range of the difference is below zero, or if
it is neutral and serves another requirement.

| Run | Hypothesis | Kept if |
|---|---|---|
| B0 | The old network, retrained on the new tiles, shows what data alone gives | (reference) |
| B1a | ResNet-34 U-Net beats B0 | RMSE at least 5% lower |
| B1b | Depth Anything V2 Small beats B1a, because it already knows depth | RMSE lower |
| B3a | A wide Huber loss (10 m) helps, because RMSE rewards the average, not the middle | RMSE lower |
| B3b | A slope term sharpens walls | RMSE not worse, walls visibly sharper |
| B3c | Drawing tall places more often helps things above 20 m | RMSE above 20 m lower, overall not worse |
| B2a | Swiss scenes help other landscapes | Swiss RMSE lower, GAMUS not worse |

Weak ideas are dropped after one short run. The best two settings are repeated with three seeds.
The final model may train for up to 60 minutes. Undo: every model is one file.

### C. Use my own photo

**C1. No training.** Goal: a clean clone shows a 3D view of the visitor's photo after two
commands. The model is one file (about 50 MB) that the owner must publish. The code checks its
SHA-256. Until it is published, `--model FILE` works. Files: `src/weights.py`. Test: a wrong or cut-off
download is refused.

**C2. Any photo.** PNG, JPG and TIFF, 8 or 16 bit, grey, transparent, turned by a phone, tiny or
huge. Files: `src/photo.py`. Test: one small file of each kind. A photo without a known scale gives
*relative* heights and says so.

**C3. Absolute heights.** The coarse elevation model (Copernicus, 30 m, free) already contains
the hills and the blurred outline of the buildings. So: keep its large shapes and add only the
fine detail of the predicted heights. Files: `src/terrain.py`. Output: GeoTIFF with the photo's
coordinates. The user can give an elevation file or control points instead, which also works
offline. Success: lower RMSE than the elevation model alone, on validation scenes in each landscape.
Where the model does not help (very coarse pixels, bare land), use the elevation model alone and say so.
Undo: `--dem-only`.

### D. See it

**D1. The standout feature: a 3D view in one HTML file.** Three.js (MIT) is bundled into the
page, so it opens from disk without internet. Orbit, first-person flight, a guided tour, click to
read height and slope, measure between two points, colour by height or slope, switch between
photo, prediction and reference. Walls are drawn as walls, not as stretched photo. Files: `viewer/`,
`src/viewer.py`. Test: a click reads the same height as the array, no request leaves the page.
Success: at least 30 frames per second on this Mac for a 1024 x 1024 photo.

**D2. Local web app.** `python -m scripts.app` opens a page to drop a photo, an optional elevation or
reference file, and get the 3D view, the scores against the reference and the downloads. Python's own web
server is enough, on this computer only. Test: upload, bad file, too large file, two at once.

### E. Tell it

README, images and numbers from repeatable runs, a requirements table with evidence, a licence
table for data and weights, a demo script.

## Order

A1, A2, A3, B, C1 to C3, D1 and D2 (D1 can be built beside B, because it needs only arrays), E.

## Rules

- Validation scores choose. Final test scores are computed once, at the end, for the old and the
  new model.
- One heavy job at a time. At least 8 GB of disk stays free.
- Three failed attempts at a fix: revert, write down why, go on.
