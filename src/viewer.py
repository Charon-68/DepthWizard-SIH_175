"""
Write the interactive 3D view: one HTML file that opens from disk, without internet.

The page itself is built once from `viewer/` and committed as `viewer/template.html`. This module
only puts the title, the photo and the heights into it. Whoever opens the file reads heights from
the same numbers that were given here, rounded to a few millimetres.
"""

import base64
import html
import io
import json
import math
import re
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

TEMPLATE = Path(__file__).resolve().parents[1] / "viewer" / "template.html"
NO_DATA = 65535  # the highest 16-bit number stands for a missing height
STEP = 0.002  # metres: finer steps would only store noise
PACK_ABOVE = 4_000_000  # pixels: larger maps are compressed, which needs a browser from 2023
WIDEST_PHOTO = 4096  # pixels along a side: more does not fit in every graphics card
PHOTO_QUALITY = 90


def encode_heights(heights: np.ndarray, known_scale: bool = True) -> tuple[np.ndarray, dict]:
    """
    Heights as 16-bit numbers: height = offset + step * number.

    The step is as fine as the range allows. It stays below a centimetre up to 655 m between the
    lowest and the highest point, and grows with the range above that.
    """
    heights = np.asarray(heights, np.float64)
    seen = np.isfinite(heights)
    if not seen.any():
        return np.full(heights.shape, NO_DATA, "<u2"), {"offset": 0.0, "step": 1.0}
    low, high = float(heights[seen].min()), float(heights[seen].max())
    step = (high - low) / (NO_DATA - 1)
    if known_scale:
        step = max(step, STEP)
    step = step or 1.0  # a flat map
    numbers = np.full(heights.shape, NO_DATA, "<u2")
    numbers[seen] = np.minimum(np.rint((heights[seen] - low) / step), NO_DATA - 1)
    return numbers, {"offset": low, "step": step}


def _as_text(numbers: np.ndarray, pack: bool) -> str:
    if not pack:
        return base64.b64encode(numbers.tobytes()).decode()
    # Neighbours are alike, so the steps along each row compress far better than the heights.
    steps = numbers.copy()
    steps[:, 1:] -= numbers[:, :-1]  # may wrap around, and wraps back in the page
    planes = (steps >> 8).astype(np.uint8).tobytes() + (steps & 255).astype(np.uint8).tobytes()
    return base64.b64encode(zlib.compress(planes, 6)).decode()


def _photo_tag(rgb: np.ndarray) -> str:
    photo = Image.fromarray(rgb)
    if max(photo.size) > WIDEST_PHOTO:
        photo.thumbnail((WIDEST_PHOTO, WIDEST_PHOTO), Image.Resampling.LANCZOS)
    file = io.BytesIO()
    photo.save(file, "JPEG", quality=PHOTO_QUALITY, subsampling=0)
    data = base64.b64encode(file.getvalue()).decode()
    return f'<img id="photo" alt="The photo from above" src="data:image/jpeg;base64,{data}">'


def _as_json(value) -> str:
    """JSON that cannot end the script element it stands in, whatever a file name contains."""
    text = json.dumps(value, ensure_ascii=True, allow_nan=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _plain(score):
    """Scores may be NumPy numbers, and undefined ones are NaN."""
    if score is None or isinstance(score, str):
        return score
    return float(score) if math.isfinite(score) else None


def write_viewer(path, rgb, layers, pixel, title, *, absolute, datum="", scores=None, notes=(),
                 credits=(), spread=None) -> Path:
    """
    Write the 3D view of one photo.

    rgb       [H, W, 3] uint8
    layers    name -> [H, W] heights in metres, NaN where nothing is known. "Estimate" comes
              first. "Reference" and "Elevation model" may follow
    pixel     metres per pixel, down and across. None when the photo has no known scale: then the
              page shows relative heights without a unit
    absolute  True for heights above `datum`, False for heights above ground
    scores    such as {"RMSE": 3.1}, the estimate against the reference
    spread    [H, W] how many metres each height of the estimate is probably wrong, if known
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("the photo must be [H, W, 3] uint8")
    if next(iter(layers), None) != "Estimate":
        raise ValueError('the first layer must be "Estimate"')
    if pixel is not None and not all(math.isfinite(side) and side > 0 for side in pixel):
        raise ValueError(f"the pixel size must be two lengths in metres, not {pixel}")
    shape = rgb.shape[:2]
    pack = shape[0] * shape[1] > PACK_ABOVE
    described, texts = [], []

    def put(name, mark, heights):
        numbers, scale = encode_heights(heights, pixel is not None)
        texts.append(f'<script type="text/plain" id="heights-{mark}">'
                     f"{_as_text(numbers, pack)}</script>")
        return {"name": name, "packed": pack, **scale}

    for name, heights in layers.items():
        if np.shape(heights) != shape:
            raise ValueError(f"{name} has the shape {np.shape(heights)}, but the photo {shape}")
        if not np.isfinite(heights).any():
            if name == "Estimate":
                raise ValueError("the estimate holds no heights")
            continue  # nothing to show, for example a reference beside the photo
        described.append(put(name, len(described), heights))
    if spread is not None and np.shape(spread) != shape:
        raise ValueError(f"the uncertainty has the shape {np.shape(spread)}, but the photo {shape}")
    doubt = None if spread is None or not np.isfinite(spread).any() else \
        put("Uncertainty", "spread", spread)
    about = {
        "title": str(title), "shape": list(shape),
        "pixel": None if pixel is None else [float(side) for side in pixel],
        "absolute": bool(absolute), "datum": str(datum), "layers": described,
        "spread": doubt,
        "scores": {str(k): _plain(v) for k, v in scores.items()} if scores else None,
        "notes": [str(note) for note in notes], "credits": [str(credit) for credit in credits],
    }
    fill = {"title": html.escape(str(title)), "photo": _photo_tag(rgb), "data": _as_json(about),
            "heights": "\n".join(texts)}
    # Split first and fill in after, so that a title can never act as one of the marks.
    pieces = re.split(r"\[\[(title|photo|data|heights)\]\]", TEMPLATE.read_text("utf-8"))
    pieces[1::2] = [fill[mark] for mark in pieces[1::2]]
    path = Path(path)
    path.write_text("".join(pieces), "utf-8")
    return path
