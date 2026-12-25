<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.jpg">
  <img src="docs/assets/hero-light.jpg" alt="DepthWizard. An aerial photo of a New York neighbourhood lies flat on the left and rises into 3D buildings and trees towards the right.">
</picture>

<sub>Banner: a photo of New York, raised from flat to its laser-measured heights by this project's renderer.</sub>

**DepthWizard looks at one photo taken from straight above, works out how tall everything in it is, and flies you through the result in 3D.**

It is built for Smart India Hackathon 2026, problem statement 26175: *Single-View Height Estimation and 3D Flythrough*.

<p align="center">
  <img src="docs/assets/flythrough.gif" width="520" alt="A camera circles rows of houses, a stream and warehouses in Philadelphia, in 3D.">
  <br>
  <sub>Made from one photo of Philadelphia that the model never saw in training. Every height here is predicted.</sub>
</p>

## Try it

You need Python 3.11 or newer. The first flight uses measured heights, so there is nothing to train.

```bash
git clone https://github.com/Charon-68/DepthWizard-SIH_175.git
cd DepthWizard-SIH_175
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.download_gamus_samples          # 5 tiles, about 55 MB
python -m scripts.flythrough --tile DC_01_25      # writes outputs/DC_01_25.gif
```

To predict heights from a photo alone, train the model. This takes about 15 minutes on an M1 MacBook Air, and uses CUDA or the CPU when there is no Apple GPU.

```bash
python -m scripts.download_gamus_samples --split train --per-city 12
python -m scripts.download_gamus_samples --split val --per-city 6
python -m scripts.download_gamus_samples --split test --per-city 6    # about 650 MB in total
python -m scripts.train                                               # writes runs/unet/best.pt
python -m scripts.evaluate                                            # prints the table below

python -m scripts.flythrough --tile PHL_5091 --split test --predicted
python -m scripts.flythrough --photo your_photo.jpg
```

## How good is it?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/comparison-dark.jpg">
  <img src="docs/assets/comparison-light.jpg" alt="Two test tiles side by side: the photo, the height measured by laser, and the height predicted by the model. The model finds roofs and tree cover, but misses the tallest blocks and draws a railway as if it were tall.">
</picture>

Error in metres on 18 test tiles the model never saw, 6 from each city. Lower is better.

| | Mean error | RMSE | RMSE, buildings | RMSE, trees |
|---|---:|---:|---:|---:|
| Same height everywhere | 6.53 | 8.64 | 4.21 | 13.28 |
| Average height of the true class | **3.59** | 5.98 | **3.75** | 9.60 |
| **DepthWizard, from the photo alone** | 3.84 | **5.97** | 4.09 | **8.54** |

The second row is a tough opponent: it is told whether each pixel is ground, building, road or tree. DepthWizard only sees the photo.

RMSE in each city:

| | Washington DC | New York | Philadelphia |
|---|---:|---:|---:|
| Same height everywhere | 11.19 | 8.83 | 4.57 |
| Average height of the true class | 7.56 | **6.01** | 3.73 |
| **DepthWizard** | **6.20** | 7.74 | **2.95** |

- **Overall it draws level with the class average**, and beats it in Washington DC and Philadelphia.
- **In New York it loses clearly.** It misses the tallest blocks and thinks a railway is tall, as the picture above shows. No New York tile helps to pick the best model either, because GAMUS has none for validation.
- **Buildings are its weak spot.** There it is hardly better than one height for everything, and in Philadelphia it is slightly worse.
- **This is a small model on a small sample**: 1.2 million parameters and 40 of the 5,004 training tiles. The numbers cannot be compared with published GAMUS results, which use the whole dataset.

## How it works

```mermaid
flowchart TB
    gamus["GAMUS tiles<br/>photo, height, class"] --> data["Dataset<br/>src/gamus_dataset.py"]
    data --> train["Training<br/>scripts/train.py"]
    train -- "best validation RMSE" --> unet["U-Net<br/>src/model.py"]
    photo["Your photo<br/>from straight above"] --> unet
    unet --> height["Height map<br/>metres per pixel"]
    height --> render["Renderer<br/>src/flythrough.py"]
    photo -- "colours" --> render
    render --> gif["3D flythrough<br/>GIF"]
    unet --> evaluate["Scores<br/>scripts/evaluate.py, src/metrics.py"]
    data -- "test tiles" --> evaluate
```

**Heights.** A U-Net maps the colour photo to metres above ground, one value per pixel. It learns from random 256 × 256 crops, and pixels without a valid measurement never count towards the loss or the score.

**Flythrough.** The renderer is plain NumPy, in under 150 lines. It follows each ray outwards over the height map and draws the first thing the ray meets, so it needs no 3D engine and no graphics card. A photo from above contains no walls, so walls get a soft, darker version of the roof colour.

**Honest scoring.** `evaluate.py` always prints two simple guesses next to the model, for every city: the same height everywhere, and the average height of each pixel's *true* class. A height model that cannot beat them has not learned much.

## Good to know about the data

[GAMUS](https://huggingface.co/datasets/earthflow/GAMUS) has 1024 × 1024 tiles of Washington DC, New York and Philadelphia, with a laser-measured height and a class for every pixel.

- A height of -5 means "not measured", and those pixels are masked. In these tiles, only Washington DC has them. New York has ground and water measured slightly below zero, down to about -3. That is real, so it counts as ground.
- New York photos end in `_IMG.h5` and all others in `_RGB.h5`. A loader that only knows `_RGB` silently skips 23% of the training tiles and 35% of the test tiles.
- The validation split has no New York tiles.

To look at the tiles yourself (all five default tiles are from Washington DC):

| Command | Shows |
|---|---|
| `python -m scripts.visualize_sample` | photo, height and class side by side |
| `python -m scripts.inspect_agl_by_class` | height statistics for each class |
| `python -m scripts.inspect_agl_edge_cases` | which classes have missing or zero heights |
| `python -m scripts.visualize_negative_agl` | where the missing heights are |
| `python -m scripts.test_dataloader` | one training batch, checked for shape and masking |

## Limits

- It expects photos taken from straight above, at about 0.33 m per pixel. At another scale, predicted heights will be wrong. `--metres-per-pixel` only changes the 3D view.
- It has only seen three cities in the eastern United States, mostly with bare trees.
- The height map has one value per pixel, so bridges and overhangs become solid blocks.

## Project layout

```text
src/        dataset, model, metrics and renderer
scripts/    commands: download, train, evaluate, flythrough, inspect
tests/      runs on tiny made-up tiles, with no download
docs/       images for this page, drawn by scripts/make_figures.py and scripts/flythrough.py
```

Run the checks with `pytest` and `ruff check .`

## Credits

The photos, heights and classes are from GAMUS by Xiong et al., [*GAMUS: A Geometry-aware Multi-modal Semantic Segmentation Benchmark for Remote Sensing Data*](https://arxiv.org/abs/2305.14914), shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images on this page are drawn from it.
