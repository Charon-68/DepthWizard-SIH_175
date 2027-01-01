# How DepthWizard works

For people who want to check, change or rebuild it. The [README](../README.md) shows how to use it.

## From photo to surface model

```mermaid
flowchart LR
    P[Photo<br>PNG, JPG, TIFF] --> R[Read<br>src/photo.py]
    R -->|colours, pixel size| N[Depth network<br>src/height_model.py]
    N -->|metres above ground| J[Join<br>src/terrain.py]
    E[Coarse elevation model<br>or measured points] --> D[Same zero level<br>src/datum.py] --> J
    J --> S[Surface model<br>GeoTIFF]
    S --> V[3D view<br>one HTML file]
    F[Reference heights] --> C[Compare<br>src/scores.py]
    S --> C --> V
```

`src/pipeline.py` runs these steps. The command `scripts/predict.py`, the page `scripts/app.py` and the
scoring all call it, so they cannot give different heights.

| The photo has | Result | File |
|---|---|---|
| no place, no scale | relative heights without a unit | `relative_height.tif` |
| no place, but you state its pixel size | metres above ground | `height_above_ground.tif` |
| a place (GeoTIFF) and an elevation model or points | metres above a named zero level | `surface_with_buildings_and_trees.tif`, `surface_large_shapes_only.tif` and `height_above_ground.tif` |
| a place, but no elevation model can be had | metres above ground, and the page says why | `height_above_ground.tif` |

Every result in metres is also saved as `scene.glb`, a 3D model with the photo on it for Blender,
PowerPoint and others (`src/glb.py`). It has at most a million triangles, so a large photo gets a coarser
net, and its walls are steep slopes. The file says which height its zero stands for.

A network that was also trained to know its errors adds `uncertainty.tif`: how many metres each height
is probably off. The 3D view then has the colouring "Uncertainty", and a click also says how wrong the
height probably is. Take it as a guide to where care is needed, not as a guarantee: it is too sure in cities
unlike those of the training, and large errors are larger than it says. One that was trained to see the lean of a photo says how far from straight above it
was taken. With `--upright`, roofs are then moved back over their feet (`src/lean.py`), and the ground
they had hidden takes the height next to it. The published model does both.

### The list of buildings

Results in metres from photos with pixels of 1 m or finer also give `buildings.geojson` for map programs and
`buildings.csv` for tables: outline, height, area, place, and ground and roof level when the heights are absolute.
`src/buildings.py` takes the places higher than 2.5 m and keeps those that look like roofs: brighter, less coloured and
rougher over a few metres than crowns. The rule was fitted on 60 American training tiles
(`scripts/evaluate_buildings.py`). On the 60 American validation tiles, with S4:

| | Entries that are buildings | Buildings that are found | Error of the height |
|---|---|---|---|
| Photo with 0.5 m pixels | 82% of 1,161 | 68% of 1,593 | 1.8 m |
| Photo with 1 m pixels | 85% of 1,007 | 59% of 1,593 | 1.8 m |

The first version of the rule (79% and 57%) was improved once, on training tiles, after its validation score was
seen. The list is a first look and not a register: dark and strongly coloured roofs are often missed, bright rock can be
listed, and houses that touch are one entry. It learned from American roofs. On the sample photo from Imphal it misses many
blue and green tin roofs. There is no true list for India here to count them.

## Reading the photo

Any size, 8 to 32 bits, one to many bands, any coordinate system, turned or upside-down grids. Deeper
colours are stretched each by itself, since satellites give them in different ranges. Empty borders are marked and never
become terrain. The size of a pixel is measured on the ground, because a degree or a web map metre
is not a metre there. Very large photos are read smaller, and the program says so.

## The network

**Depth Anything V2 Small** (24.7 million weights, Apache 2.0), a network that was pretrained to see
depth in ordinary photos. Its last layer gives metres above ground here, and all of it was trained
further on laser heights. The larger versions may not be used commercially, so they were left out.

- **One scale.** A house seen from twice as far looks like a shed. So every photo is first resampled
  to 0.5 m per pixel. That is why the pixel size matters.
- **Windows.** The photo is read in overlapping windows of 518 pixels that fade into each other. Memory
  stays the same for any photo, and things far away cannot change a height.
- **Training** (`scripts/train.py`): random places at random turns, with changed brightness, contrast,
  tint and sharpness and a scale that is up to 20% off, because real photos differ in all of these.
  Every city is drawn equally often. The loss is Huber's: squared for small errors, straight for large
  ones, so a few laser faults cannot rule it. The kept weights are a running average, so no lucky
  moment is picked.

What was tried, kept and dropped is in [EXPERIMENTS.md](EXPERIMENTS.md).

## Calibration

A photo from above hardly shows how high the ground lies. A free 30 m elevation model does, but it
blurs every building. So the large shapes come from the elevation model and the detail from the
network:

> surface = elevation model + (heights above ground - the same heights blurred by 30 m)

The blur removes what the elevation model already knows. If the network is wrong about a whole
district, the mistake cancels out. The width of 30 m was compared with 10 to 100 m on validation
scenes. From 30 to 60 m the error differs by less than 0.05 m. For elevation models with cells below
25 m the width is half a cell, and below 4 m nothing is added, because such a model already shows the
buildings.

**Two versions, always.** One surface has buildings and trees, the other only the large shapes, which
is the elevation model on the photo's pixels. Both are saved and, with a reference, both are scored.
Which one is closer depends on what it is compared with. On 12 Swiss validation scenes, with an
earlier model (S2), RMSE in metres:

| Compared with | Large shapes only | With buildings and trees |
|---|---|---|
| Laser | 7.97 | **6.86** |
| SRTM, averages of its cells | **3.85** | 4.40 |
| SRTM, pixel by pixel | **3.85** | 5.42 |

Real buildings are errors in the eyes of a model that does not show them. A third way, forcing the
average of each 30 m cell to match, was no better in either case and was dropped.

**Measured points** move the surface: by the median difference, and from six points on also by a
tilt. Points that disagree with the rest get less say.

**Zero levels.** A height counts from something. In southern India the sea lies 60 to 100 m below the
ellipsoid that GPS uses, so mixing them up ruins any comparison.

| Name | Used by | Code |
|---|---|---|
| EGM2008 geoid | Copernicus GLO-30 | EPSG:3855 |
| EGM96 geoid | SRTM | EPSG:5773 |
| WGS 84 ellipsoid | GPS, CartoDEM | EPSG:4979 |

`src/datum.py` converts between them without internet, with at most 0.16 m of error in India. The result
names its zero level in the tag `vertical_datum`. A reference with another zero level is converted before
the comparison. A file that does not say is never converted silently: the program states what it assumed,
and when the difference fits another zero level it names it.

## The 3D view

One HTML file without any outside part, so it opens from a memory stick on a computer without
internet. The heights are stored in steps of 2 mm next to the photo.

- **Tops and walls.** Every pixel is a small tile at its own height. Where the height jumps, an upright
  wall closes the gap, so the photo is never stretched over a wall and there are no holes.
- **Honest numbers.** A click reads the stored heights, not the drawing. Changing the height scale or the
  light never changes a number. "Upright walls" straightens soft roof edges in the picture only.
- **Flight.** The camera stops above the ground. Slow computers get a coarser picture while it moves.
- **Level ground.** "Land" marks where a circle of a chosen width fits on ground no steeper than a chosen
  slope. The heights are averaged over cells of about 1 m first, a step of more than 0.3 m inside a cell
  counts as an obstacle, and level pieces that stand more than 2 m above most of their surroundings are
  taken for roofs. Water looks level too, so the person leaves it out with a click. Wires, soft ground and
  small things are not in the heights: it is a first look, not a clearance to land.
- The source is in `viewer/`. `npm run build` there makes `viewer/template.html`, which `src/viewer.py` fills.

Measured on an M1 MacBook Air with Chrome, in a window of 2256 x 1800 pixels: 60 pictures per second in
flight, and 0.7 s to open a photo of 1024 x 1024 pixels, 1.1 s for 12 megapixels.

## The page and safety

`scripts/app.py` uses Python's own web server and answers this computer only. Requests that come from
other websites are refused. Files from users are read by format, not by name, with limits on size. The
model is a `safetensors` file, which can hold numbers but no code, and its checksum is compared after the
download. Nothing is sent anywhere, except the request for the elevation model, which names the
tile and the part of it around the photo.

## Data and licences

[DATA.md](DATA.md) lists every source, what is wrong with it and what its licence asks for.

## Results

RMSE in metres of the absolute heights against laser, on 24 French scenes. France is in no training and no choice was made on it. The test was run once,
after its [rules were published](EXPERIMENTS.md#the-final-test):

| | All | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|
| Elevation model alone (Copernicus, 30 m) | 9.32 | 16.35 | 1.99 | 4.62 | 7.41 |
| Version 1 | 9.50 | 16.12 | 3.28 | 4.83 | 8.17 |
| **DepthWizard** | **7.58** | **13.20** | **1.35** | **3.42** | **6.49** |

The gain is 1.74 m (95% range 1.19 to 2.38). Mean error 3.31 m, for the elevation model alone 4.20 m. Correlation inside a scene 0.89 against 0.74.
On 150 American tiles the heights above ground are 3.98 m off (RMSE). Other tiles of those cities were in the training.

**In India no gain was measured.** On open ground in Kerala it is a tie (2.32 against 2.30 m). In six scenes in Chamoli ours is 10.66 m from a stereo
surface that is itself metres off, the elevation model alone 10.56 m.

Against SRTM, which shows no single buildings, the elevation model alone is closer (4.17 against 5.09 m). So you always get both versions as
files, each with its own score.

## Limits

- **Tall things come out too low.** In the final test, things of 20 m and taller are 12 m too low on average in France and
  7 m in American cities.
- **From straight above only.** A photo taken at an angle gives wrong heights without a warning.
- **Coarse pixels add less.** On sharp photos reduced to 10 m per pixel the photo still lowers the error against laser,
  but by 0.2 m instead of 1.4 m ([table](EXPERIMENTS.md#how-coarse-may-the-pixels-be)). Beyond 10 m only the elevation model
  is used, and also for photos above 3 m per pixel that show more than 100 square kilometres, since the time grows with
  the area: about 3 seconds for a square kilometre on a laptop. No photo of a real coarse sensor was tested.
- **India: no proven gain.** In the closed squares of Kerala the final model ties with the elevation model alone on open ground (2.32 against
  2.30 m) and shows no gain on the 46 raised places (5.08 against 4.90 m). In Chamoli it is slightly farther from a stereo surface (10.66 against
  10.56 m). See [EXPERIMENTS.md](EXPERIMENTS.md#the-final-test). On satellite photos of New Delhi, buildings of 19 m on average come out at about 7 m, and
  the error is larger than that of one guess for all ([test](EXPERIMENTS.md#new-delhi-how-good-is-version-20-on-buildings-there)).
- **The elevation model has a date.** What was built since is missing in it, and the photo's detail
  replaces only part of that.

## Doing it again

```bash
python -m scripts.fetch_scenes                      # laser scenes, about 1 GB
python -m scripts.download_gamus_samples --tiles splits/v2.json --out data/gamus_v2
python -m scripts.scenes_to_tiles --scenes data/scenes --out data/gamus_v2
python -m scripts.train --data data/gamus_v2 --out runs/mine
python -m scripts.evaluate_scenes --split val runs/mine/model.safetensors
```
