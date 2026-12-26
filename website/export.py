"""
Run the program on the scenes of the website and save every step of it for the page.

    python -m website.export --model ../models/C5b/model.safetensors [--only imphal ...]

For each scene ../website/scenes/<name>/ gets
    photo.webp    the sharp photo
    small.webp    a small one for the list
    layers.bin    what each step makes, on a grid of about 1 m, packed (see `pack`)
    scene.json    texts, sizes, measured numbers and where each layer lies in layers.bin
    view.html     the full 3D view, as the program writes it

Nothing is made up for the page: each layer is an intermediate result of src/pipeline.py. The one
thing the program does not save itself is what the encoder says about each patch of the photo. Its
three strongest directions are shown as red, green and blue.
"""

import argparse
import json
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.buildings import find_buildings
from src.height_model import HeightModel, pick_device
from src.photo import Photo, read_photo
from src.pipeline import _compare, estimate, view
from src.terrain import detail_width, ground_pixel, read_elevation, smooth

HERE = Path(__file__).parent
SHOWCASE = HERE.parents[1] / "data" / "showcase"
OUT = HERE.parents[1] / "website" / "scenes"
CELL = 1.0  # metres, of the grid on the page
PATCH = 14  # pixels along one patch of the encoder


class Listener:
    """Writes down what the network says besides the heights, window by window."""

    def __init__(self, model: HeightModel):
        self.model, self.windows = model, []
        self.asked = model.network.everything
        model.network.everything = self.listen

    def listen(self, image, sharpness=None):
        heard = []
        hook = self.model.network.network.backbone.register_forward_hook(
            lambda module, given, told: heard.append(told)
        )
        found = self.asked(image, sharpness)
        hook.remove()
        patches = getattr(heard[0], "feature_maps", heard[0])[-1][0].float().cpu()
        rows, columns = (side // PATCH for side in image.shape[-2:])
        kinds = found["kinds"][0].softmax(0).cpu() if "kinds" in found else None
        self.windows.append((patches[-rows * columns :].reshape(rows, columns, -1), kinds))
        return found

    def places(self, shape, pixel) -> list[tuple[slice, slice]]:
        """The windows of HeightModel.look, in its order."""
        from src.height_model import _starts

        spans = [max(1, round(518 / (side / self.model.pixel))) for side in pixel]
        shared = [max(1, round(126 / (side / self.model.pixel))) for side in pixel]
        return [
            (slice(top, min(shape[0], top + spans[0])), slice(left, min(shape[1], left + spans[1])))
            for top in _starts(shape[0], spans[0], shared[0])
            for left in _starts(shape[1], spans[1], shared[1])
        ]


def fitted(layer: torch.Tensor, shape, mode="bilinear") -> torch.Tensor:
    """[C, H, W] in another size."""
    options = {} if mode == "nearest" else {"antialias": True}
    return torch.nn.functional.interpolate(layer[None], size=shape, mode=mode, **options)[0]


def colours(listener: Listener, places, shape) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Patches as colours and kinds as shares, both [H, W, 3], and what the colours keep."""
    every = torch.cat([p.reshape(-1, p.shape[-1]) for p, _ in listener.windows])
    middle = every.mean(0)
    # Exact, not torch.pca_lowrank: that starts at random, so colours changed from run to run.
    # A way and its mirror image are equally right. Its largest number is made positive.
    apart = (every - middle).double()
    strength, ways = torch.linalg.eigh(apart.T @ apart)
    strength, ways = strength.flip(0)[:3], ways.flip(1)[:, :3].to(every.dtype)
    ways = ways * ways.gather(0, ways.abs().argmax(0, keepdim=True)).sign()
    whole = float(((every - middle) ** 2).sum())
    if whole <= 1e-9 * float((every**2).sum()):  # one colour everywhere, only rounding noise left
        ways, whole = torch.zeros_like(ways), 0.0
    kept = float(strength.sum()) / whole if whole else 1.0
    low, high = torch.quantile((every - middle) @ ways, torch.tensor([0.02, 0.98]), dim=0)
    # A way in which the patches hardly differ stays grey. Stretched, it would be noise or 0 / 0.
    spread = (high - low).clamp(min=max(1e-3 * float((high - low).max()), 1e-12))
    total = torch.zeros(6, *shape)
    weight = torch.zeros(shape)
    for (patches, kinds), (rows, columns) in zip(listener.windows, places, strict=True):
        size = (rows.stop - rows.start, columns.stop - columns.start)
        colour = (((patches - middle) @ ways - (low + high) / 2) / spread + 0.5).clamp(0, 1)
        down, across = (
            torch.minimum(torch.arange(1, n + 1), torch.arange(n, 0, -1)).float().clamp(max=126)
            for n in size
        )
        fade = down[:, None] * across
        total[:3, rows, columns] += fitted(colour.permute(2, 0, 1), size, "nearest") * fade
        if kinds is not None:
            total[3:, rows, columns] += fitted(kinds, size) * fade
        weight[rows, columns] += fade
    total /= weight
    return (
        total[:3].permute(1, 2, 0).numpy(),
        total[3:].permute(1, 2, 0).numpy() if kinds is not None else None,
        kept,
    )


def sky(heights: np.ndarray, cell: float, ways: int = 16, far: float = 60.0) -> np.ndarray:
    """The share of the sky that each cell sees, from the horizon in 16 directions."""
    seen = np.zeros(heights.shape, np.float32)
    filled = np.where(np.isfinite(heights), heights, np.nanmin(heights))
    steps = np.unique(np.round(np.geomspace(1, far / cell, 14)).astype(int))
    for way in np.arange(ways) * 2 * np.pi / ways:
        rise = np.zeros(heights.shape, np.float32)
        for step in steps:
            down, across = round(step * np.sin(way)), round(step * np.cos(way))
            moved = np.roll(filled, (-down, -across), (0, 1))
            if down:
                (moved[-down:] if down > 0 else moved[:-down])[...] = -1e6
            if across:
                (moved[:, -across:] if across > 0 else moved[:, :-across])[...] = -1e6
            rise = np.maximum(rise, (moved - filled) / (np.hypot(down, across) * cell))
        seen += 1 - rise / np.sqrt(1 + rise**2)
    return seen / ways


class Pack:
    """One file for all layers. Heights as two bytes, high and low apart, which packs better."""

    def __init__(self):
        self.parts, self.where, self.size = [], {}, 0

    def add(self, name: str, planes: np.ndarray, **about) -> None:
        packed = zlib.compress(np.ascontiguousarray(planes).tobytes(), 9)
        self.where[name] = {
            "from": self.size,
            "bytes": len(packed),
            "shape": list(planes.shape),
            **about,
        }
        self.parts.append(packed)
        self.size += len(packed)

    def heights(self, name: str, values: np.ndarray) -> None:
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        step = max((high - low) / 65534, 1e-3)
        numbers = np.where(np.isfinite(values), np.round((values - low) / step) + 1, 0)
        numbers = np.nan_to_num(numbers).astype(np.uint16)
        self.add(name, np.stack([numbers >> 8, numbers & 255]).astype(np.uint8), low=low, step=step)

    def picture(self, name: str, shares: np.ndarray) -> None:
        shares = np.nan_to_num(shares).clip(0, 1)
        self.add(
            name,
            np.moveaxis((shares * 255 + 0.5).astype(np.uint8), -1, 0)
            if shares.ndim == 3
            else (shares * 255 + 0.5).astype(np.uint8),
        )


def gain(photo: Image.Image) -> float:
    """By how much the page lifts the light of a photo, so that all of them look equally bright."""
    small = np.asarray(photo.resize((128, 128)).convert("L"), np.float32) / 255
    return round(float(np.clip(0.21 / np.mean(small**2.2), 0.8, 2.0)), 2)


def tidy(scores: dict | None) -> dict | None:
    return scores and {
        name: None if value is None else round(float(value), 3) for name, value in scores.items()
    }


def export(name: str, scene: dict, model: HeightModel) -> None:
    began = time.time()
    source, out = SHOWCASE / name, OUT / name
    out.mkdir(parents=True, exist_ok=True)
    truth = None
    if (source / "photo.tif").exists():
        photo = read_photo(source / "photo.tif")
        dem = read_elevation(source / "dem.tif", zero="egm2008")
        dem = replace(dem, source="Copernicus GLO-30")
        reference = source / "reference.tif"
        reference = read_elevation(reference, zero="egm2008") if reference.exists() else None
        sharp = Image.fromarray(read_photo(source / "sharp.tif").rgb)
    else:  # a tile of a data set: no place on Earth, but measured heights above ground
        rgb, truth, pixel = tile(name, scene)
        photo = Photo(rgb, np.ones(rgb.shape[:2], bool), (pixel, pixel))
        dem = reference = None
        sharp = Image.fromarray(rgb)
    listener = Listener(model)
    result = estimate(photo, model, dem, reference=reference, upright=scene.get("upright", False))
    model.network.everything = listener.asked
    places = listener.places(photo.valid.shape, photo.pixel)
    patches, kinds, kept = colours(listener, places, photo.valid.shape)

    extent = [n * side for n, side in zip(photo.valid.shape, photo.pixel, strict=True)]
    cell = min(CELL, max(extent) / 512)
    grid = tuple(round(length / cell) for length in extent)

    def small(layer):
        layer = torch.from_numpy(np.asarray(layer, np.float32))
        if layer.ndim == 2:
            return fitted(layer[None], grid)[0].numpy()
        return fitted(layer.permute(2, 0, 1), grid).permute(1, 2, 0).numpy()

    pack = Pack()
    above = np.clip(small(result.above_ground), 0, None)
    pack.heights("above", above)
    heights = small(result.heights)
    pack.heights("surface", heights)
    pack.picture("sky", sky(heights, cell))
    whole = tuple(
        max(1, round(n * side / (PATCH * model.pixel)))
        for n, side in zip(photo.valid.shape, photo.pixel, strict=True)
    )
    pack.picture(
        "patches",
        fitted(torch.from_numpy(patches).permute(2, 0, 1), whole, "nearest")
        .permute(1, 2, 0)
        .numpy(),
    )
    if kinds is not None:
        pack.picture("kinds", small(kinds))
    if result.coarse is not None:
        pack.heights("coarse", small(result.coarse))
        side = max(ground_pixel(dem.crs, dem.transform, dem.heights.shape))
        width = detail_width(side)
        pack.heights("low", small(smooth(result.above_ground, photo.pixel, width)))
        blocks = tuple(max(1, round(length / side)) for length in extent)
        pack.heights(
            "blocks", fitted(torch.from_numpy(small(result.coarse))[None], blocks)[0].numpy()
        )
    laser = result.reference if truth is None else truth
    scores, alone = result.scores, result.baseline
    if laser is not None:
        pack.heights("laser", small(laser))
        if truth is not None:
            scores = _compare(result.above_ground, truth)
    buildings = find_buildings(photo, result.above_ground, result.surface)
    pins = []
    for b in sorted(buildings, key=lambda b: -b.height):
        x, y = (b.x, b.y) if photo.crs is None else ~photo.transform * (b.x, b.y)
        at = (x / photo.valid.shape[1], y / photo.valid.shape[0])
        if (
            0.08 < min(at)
            and max(at) < 0.92
            and b.area > 60
            and all(np.hypot(at[0] - p["at"][0], at[1] - p["at"][1]) > 0.16 for p in pins)
        ):
            pins.append(
                {
                    "at": [round(v, 4) for v in at],
                    "height": round(b.height, 1),
                    "area": round(b.area),
                }
            )
        if len(pins) == 5:
            break
    sharp.save(out / "photo.webp", quality=84, method=6)
    sharp.crop((0, sharp.height // 8, sharp.width, sharp.height * 7 // 8)).resize((480, 360)).save(
        out / "small.webp", quality=78, method=6
    )
    (out / "layers.bin").write_bytes(b"".join(pack.parts))
    view(result, out / "view.html", scene["title"])
    about = {key: scene[key] for key in ("title", "country", "what", "text", "kind", "credit")} | {
        "size_m": [round(length, 1) for length in extent][::-1],
        "cell_m": cell,
        "grid": list(grid),
        "photo_pixel_m": extent[0] / sharp.height,
        "seen_pixel_m": photo.pixel[0],
        "gain": gain(sharp),
        "windows": [
            [
                round(v, 4)
                for v in (
                    c.start / photo.valid.shape[1],
                    r.start / photo.valid.shape[0],
                    c.stop / photo.valid.shape[1],
                    r.stop / photo.valid.shape[0],
                )
            ]
            for r, c in places
        ],
        "patches": [int(np.prod(whole)), int(listener.windows[0][0].shape[-1])],
        "patch_m": PATCH * model.pixel,
        "colours_keep": round(kept, 3),
        "datum": result.datum or "ground",
        "surface": [round(float(np.nanmin(heights))), round(float(np.nanmax(heights)))],
        "above_max": round(float(np.nanpercentile(above, 99.9)), 1),
        "buildings": len(buildings),
        "pins": pins,
        "scores": tidy(scores),
        "alone": tidy(alone),
        "notes": result.notes,
        "network": model.name,
        "layers": pack.where,
    }
    (out / "scene.json").write_text(json.dumps(about, separators=(",", ":")), "utf-8")
    print(
        f"{name}: {time.time() - began:.0f} s, {len(places)} windows, grid {grid}, "
        f"{pack.size / 1e6:.1f} MB, {len(buildings)} buildings, {tidy(scores)}, alone "
        f"{tidy(alone)}",
        flush=True,
    )


def tile(name: str, scene: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Photo, measured heights above ground and pixel size of a tile from a data set."""
    if "h5" in scene:
        import h5py

        root = HERE.parents[1] / "data" / "gamus_v2"

        def read(path):
            with h5py.File(path) as file:
                return file[list(file)[0]][()]

        rgb = read(next((root / "images/val").glob(scene["h5"] + "_*")))
        heights = read(next((root / "heights/val").glob(scene["h5"] + "_*"))).astype(np.float32)
        heights[heights < -4] = np.nan
        return np.ascontiguousarray(rgb).astype(np.uint8), heights, scene["pixel_m"]
    folder = SHOWCASE / name
    rgb = np.asarray(Image.open(folder / f"{scene['tile']}.jpg").convert("RGB"))
    numbers = np.asarray(Image.open(folder / f"{scene['tile']}_h.png")).astype(np.float32)
    heights = np.where(numbers == 0, np.nan, (numbers - 500) / 50)
    pixel = json.loads((folder / f"{scene['tile']}.json").read_text())["photo"]["metres_per_pixel"]
    left, top, size = (round(v / pixel) for v in scene["cut_m"])
    part = slice(top, top + size), slice(left, left + size)
    return rgb[part].copy(), heights[part].copy(), pixel


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Save each step of the program for the website.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="names from website/scenes.json")
    args = parser.parse_args(argv)
    scenes = json.loads((HERE / "scenes.json").read_text("utf-8"))
    model = HeightModel.load(args.model, pick_device())
    for name in args.only or scenes:
        export(name, scenes[name], model)
    done = [name for name in scenes if (OUT / name / "scene.json").exists()]
    (OUT / "list.json").write_text(
        json.dumps(
            [
                {"name": name}
                | {
                    k: json.loads((OUT / name / "scene.json").read_text("utf-8"))[k]
                    for k in ("title", "country", "what", "kind")
                }
                | {"short": scenes[name].get("short", scenes[name]["title"])}
                for name in done
            ]
        ),
        "utf-8",
    )


if __name__ == "__main__":
    main()
