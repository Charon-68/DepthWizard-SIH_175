# DepthWizard

**One photo from straight above in, a surface model you can measure and fly through out.** It runs on your own computer, also without internet.

Built for Smart India Hackathon 2026, problem 26175 of ISRO, *Single-View Height Estimation and 3D Flythrough*. [What was asked, and where to see it](docs/REQUIREMENTS.md).

**[See it work on eight places, in your browser](https://charon-68.github.io/DepthWizard-SIH_175/)**. How far the work is: [project/START_HERE.md](project/START_HERE.md).

![A photo of an old town from above, the estimated heights in colours, and the same heights with the photo on them](docs/assets/photo_heights_scene.jpg)

*Left the photo, then the heights the program estimated from it, then the photo on those heights. St. Gallen, Switzerland, made with an earlier model. Against laser it is 5.5 m off here (RMSE), the elevation model alone 8.2 m. Photo: swisstopo.*

> **The model is published and the final test has been run.** The pictures and the website still show an earlier model.

## Try it

You need [Python 3.11 to 3.14](https://www.python.org/downloads/) (best is 3.13, and 3.15 is still too new for some of the libraries), about 2.5 GB of disk space. The first start downloads the trained model (671 MB) and checks it.

```bash
git clone --depth 1 -b depthwizard/v2 https://github.com/Charon-68/DepthWizard-SIH_175.git
cd DepthWizard-SIH_175
sh start.sh
```

A page opens in your browser. Click one of the five samples (two are in India), or drop your own photo on it. On Windows, start `start.bat` instead. A Windows computer at GitHub runs it on each change, but no person has tried it on a real one yet.

| Your photo | You get |
|---|---|
| PNG or JPG | relative heights, without a unit |
| PNG or JPG, and you state how large a pixel is | metres above ground |
| GeoTIFF | metres above sea level, on the same grid as the photo |

Every result has a GeoTIFF for QGIS or ArcGIS, a 3D view in one file that opens by a double click, and, when the scale is known, a 3D model (GLB) for Blender or PowerPoint and a list of the buildings with their heights for maps and tables (GeoJSON, CSV; in tests on American cities 4 of 5 entries were right and a third of the buildings was missing). In the 3D view you can orbit, fly, take a tour, read the height and slope of any point, measure along a line, compare with a reference, see where water would stand at a chosen level (an illustration, not a forecast), and find level ground that is wide enough to land or to put up tents (a first look, not a clearance).

![The 3D view of the same town with its controls](docs/assets/app.jpg)

Without a browser:

```bash
.venv/bin/python -m scripts.predict your_photo.jpg --metres-per-pixel 0.5
.venv/bin/python -m scripts.predict your_photo.tif --reference laser_heights.tif
```

**No internet?** The samples work offline. For your own GeoTIFF add an elevation file of the area, or a table of measured points. Without either, you still get metres above ground.

## How good is it?

RMSE in metres of the absolute heights against laser, on 24 French scenes. France is in no training and no choice was made on it. The test was run once,
after its [rules were published](docs/EXPERIMENTS.md#the-final-test):

| | All | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|
| Elevation model alone (Copernicus, 30 m) | 9.32 | 16.35 | 1.99 | 4.62 | 7.41 |
| Version 1 | 9.50 | 16.12 | 3.28 | 4.83 | 8.17 |
| **DepthWizard** | **7.58** | **13.20** | **1.35** | **3.42** | **6.49** |

The gain is 1.74 m (95% range 1.19 to 2.38). Mean error 3.31 m, for the elevation model alone 4.20 m. Correlation inside a scene 0.89 against 0.74.
On 150 American tiles the heights above ground are 3.98 m off (RMSE). Other tiles of those cities were in the training.

**In India no gain was measured.** On open ground in Kerala it is a tie (2.32 against 2.30 m). In six scenes in Chamoli ours is 10.66 m from a stereo
surface that is itself metres off, the elevation model alone 10.56 m. On 95 satellite photos of New Delhi it gives buildings of 19 m on average only
about 7 m ([test](docs/EXPERIMENTS.md#new-delhi-how-good-is-version-20-on-buildings-there)).

Against SRTM, which shows no single buildings, the elevation model alone is closer (4.17 against 5.09 m). So you always get both versions as
files, each with its own score.

## How it works

A depth network, trained further on laser heights, says how far everything stands above the ground. It cannot see how high the ground itself lies. That comes from a free elevation model with 30 m cells, or from points you measured. DepthWizard keeps the large shapes of that model, adds the detail from the photo, and converts between zero levels, because sea level and the ellipsoid of GPS are up to 100 m apart in India.

## Limits

- **Straight from above only.** Photos taken at an angle give wrong heights, and the program does not notice.
- **Tall things come out too low**, those of 20 m and more by about 12 m on average in France and 7 m in American cities.
- **A wrong pixel size makes every height wrong.** GeoTIFFs carry it, other photos do not.
- **Coarse photos add less detail.** Up to 10 m per pixel the photo helps, tested on reduced sharp photos only.
- **No proven gain in India,** and buildings in New Delhi come out far too low. See above. No Indian place was in the training.
- Not for rescue, building or flying. The heights are estimates, often several metres off.

## For developers

```bash
pip install -r requirements-dev.txt
pytest                                    # made-up tiles, no download
python -m scripts.download_gamus_samples --tiles splits/v2.json --out data/gamus_v2
python -m scripts.train --data data/gamus_v2 --out runs/mine
```

| | |
|---|---|
| [TECHNICAL.md](docs/TECHNICAL.md) | how it works, results, limits |
| [EXPERIMENTS.md](docs/EXPERIMENTS.md) | what was tried, also what did not work |
| [DATA.md](docs/DATA.md) | sources, licences and faults in the data |
| [train_on_gpu.ipynb](notebooks/train_on_gpu.ipynb) | longer training on a cloud GPU. Not yet run there |

## Credits

Network: [Depth Anything 3 Mono-Large](https://github.com/ByteDance-Seed/Depth-Anything-3) (Apache 2.0). Training photos and heights: [GAMUS](https://huggingface.co/datasets/earthflow/GAMUS), [Overhead Geopose](https://arxiv.org/abs/2007.00729) and [GeoNRW](https://doi.org/10.21227/s5xq-b822) with data of Geobasis NRW (all CC BY 4.0), and the Federal Office of Topography swisstopo. Elevation model: Copernicus DEM GLO-30, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. 3D engine: [three.js](https://threejs.org) (MIT). All licences are in [DATA.md](docs/DATA.md).
