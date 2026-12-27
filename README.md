# DepthWizard

**One photo from straight above in, a surface model you can measure and fly through out.** It runs on your own computer, also without internet.

Built for Smart India Hackathon 2026, problem 26175 of ISRO, *Single-View Height Estimation and 3D Flythrough*. [What was asked, and where to see it](docs/REQUIREMENTS.md).

**[See it work on eight places, in your browser](https://charon-68.github.io/DepthWizard-SIH_175/)**. How far the work is: [project/START_HERE.md](project/START_HERE.md).

![A photo of an old town from above, the estimated heights in colours, and the same heights with the photo on them](docs/assets/photo_heights_scene.jpg)

*Left the photo, then the heights the program estimated from it, then the photo on those heights. St. Gallen, Switzerland, best model so far. Against laser it is 5.5 m off here (RMSE), the elevation model alone 8.2 m. Photo: swisstopo.*

> **Work in progress.** The app works from upload to 3D view. The final model has not been trained, the final test has not been run, and no model is published yet. So you need a model file of your own to run it. The scores below come from validation scenes, on which choices were made.

## Try it

You need [Python 3.11 to 3.14](https://www.python.org/downloads/) (best is 3.13, and 3.15 is still too new for some of the libraries), about 1.5 GB of disk space and a trained model file.

```bash
git clone -b depthwizard/v2 https://github.com/Charon-68/DepthWizard-SIH_175.git
cd DepthWizard-SIH_175
sh start.sh --model your_model.safetensors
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
.venv/bin/python -m scripts.predict your_photo.jpg --metres-per-pixel 0.5 --model your_model.safetensors
.venv/bin/python -m scripts.predict your_photo.tif --reference laser_heights.tif --model your_model.safetensors
```

**No internet?** The samples work offline. For your own GeoTIFF add an elevation file of the area, or a table of measured points. Without either, you still get metres above ground.

## How good is it so far?

RMSE in metres of the absolute heights, on 12 Swiss validation scenes of 1 km (three per landscape):

| | All | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|
| **Against laser** | | | | | |
| Elevation model alone (Copernicus, 30 m) | 7.85 | 9.68 | 2.81 | 8.57 | 8.48 |
| Version 1 | 7.99 | 9.61 | 2.97 | 8.75 | 8.82 |
| Best model so far | **6.49** | **7.91** | **2.16** | **6.75** | **7.47** |
| **Against SRTM, averages of its 30 m cells** | | | | | |
| Elevation model alone | **4.28** | **3.34** | **2.30** | **5.28** | **5.37** |
| Best model so far | 5.60 | 4.41 | 2.73 | 7.35 | 6.63 |

So the photo brings the result closer to real heights, and farther from SRTM, which shows no single
buildings. So you always get both versions as files, each with its own score. Mean error against laser: 3.64 m, for the elevation model
alone 4.75 m. Correlation inside a scene: 0.95 against 0.93.

## How it works

A depth network, trained further on laser heights, says how far everything stands above the ground. It cannot see how high the ground itself lies. That comes from a free elevation model with 30 m cells, or from points you measured. DepthWizard keeps the large shapes of that model, adds the detail from the photo, and converts between zero levels, because sea level and the ellipsoid of GPS are up to 100 m apart in India.

## Limits

- **Straight from above only.** Photos taken at an angle give wrong heights, and the program does not notice.
- **Tall things come out too low**, those of 20 m and more by about 7 m on average.
- **A wrong pixel size makes every height wrong.** GeoTIFFs carry it, other photos do not.
- **Coarse photos add less detail.** Up to 10 m per pixel the photo helps, tested on reduced sharp photos only.
- **Hardly measured in India.** In Imphal and near Kochi the elevation model alone is closer to laser on open ground. On the few large roofs measured in Imphal ours is closer. The closed Indian tests have not been run yet.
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

Network: [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) (Apache 2.0). Training heights: [GAMUS](https://huggingface.co/datasets/earthflow/GAMUS) (CC BY 4.0) and swisstopo. Elevation model: Copernicus DEM GLO-30, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. 3D engine: [three.js](https://threejs.org) (MIT). All licences are in [DATA.md](docs/DATA.md).
