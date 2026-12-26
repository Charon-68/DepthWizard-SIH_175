"""
The scene as a 3D model (GLB, binary glTF 2.0) for Blender, PowerPoint, Windows 3D Viewer and
others.

It is a net of points with the photo on it: one unit is one metre, x is east, y is up, z is south.
Between two points a wall is a steep slope. The 3D view of this project draws walls upright.
"""

import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

MOST = 1_000_000  # triangles: more make slides and older computers slow
WIDEST = 4096  # pixels of the photo: more do not fit into some graphics cards
FLOAT, WHOLE = 5126, 5125  # numbers of the format for 32-bit values
POINTS, CORNERS = 34962, 34963


def _places(count: int, step: int) -> np.ndarray:
    """Every `step`-th pixel, beginning so that both ends are left out alike."""
    return np.arange(((count - 1) % step) // 2, count, step)


def _normals(heights: np.ndarray, down: float, across: float) -> np.ndarray:
    """The upright direction at each point. Beside a gap the slope is not known: taken as flat."""
    rise_down, rise_across = np.gradient(heights, down, across)
    normal = np.stack([-rise_across, np.ones_like(heights), -rise_down], -1)
    normal[~np.isfinite(normal).all(-1)] = (0, 1, 0)
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def write_glb(path: Path, rgb: np.ndarray, heights: np.ndarray, pixel: tuple[float, float],
              extras: dict | None = None, most: int = MOST) -> Path:
    """
    heights   metres, NaN where nothing is known
    pixel     metres per pixel, down and across
    extras    more to write into the file, such as the coordinates
    most      triangles. A larger photo gets a coarser net
    """
    rows, columns = heights.shape
    step = max(1, math.ceil(math.sqrt(2 * rows * columns / most)))
    down, across = _places(rows, step), _places(columns, step)
    net = heights[np.ix_(down, across)].astype(np.float64)
    known = np.isfinite(net)
    if min(net.shape) < 2 or not known.any():
        raise ValueError("there are no heights to make a 3D model from")
    lowest = float(net[known].min())

    z, x = np.meshgrid((down - (rows - 1) / 2) * pixel[0], (across - (columns - 1) / 2) * pixel[1],
                       indexing="ij")
    place = np.stack([x, net - lowest, z], -1)[known].astype("<f4")
    normal = _normals(net, step * pixel[0], step * pixel[1])[known].astype("<f4")
    v, u = np.meshgrid((down + 0.5) / rows, (across + 0.5) / columns, indexing="ij")
    photo = np.stack([u, v], -1)[known].astype("<f4")

    number = np.cumsum(known).reshape(known.shape) - 1
    a, b, c, d = (number[:-1, :-1], number[1:, :-1], number[:-1, 1:], number[1:, 1:])
    whole = known[:-1, :-1] & known[1:, :-1] & known[:-1, 1:] & known[1:, 1:]
    corners = np.stack([a, b, c, c, b, d], -1)[whole].astype("<u4")
    if not corners.size:
        raise ValueError("there are no heights to make a 3D model from")

    picture = Image.fromarray(rgb)
    picture.thumbnail((WIDEST, WIDEST))
    jpeg = io.BytesIO()
    picture.save(jpeg, "JPEG", quality=90)

    data, views = b"", []
    for part, use in ((place, POINTS), (normal, POINTS), (photo, POINTS), (corners, CORNERS),
                      (jpeg.getvalue(), None)):
        part = part if isinstance(part, bytes) else part.tobytes()
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(part)}
                     | ({"target": use} if use else {}))
        data += part + bytes(-len(part) % 4)

    about = {
        "asset": {"version": "2.0",
                  "generator": "DepthWizard: estimated from one photo, not measured",
                  "extras": {"height_of_zero": lowest, "unit": "metre"} | (extras or {})},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": path.stem}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                    "indices": 3, "material": 0}]}],
        "materials": [{"name": "photo", "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 4, "mimeType": "image/jpeg"}],
        "accessors": [
            {"bufferView": 0, "componentType": FLOAT, "count": len(place), "type": "VEC3",
             "min": place.min(0).tolist(), "max": place.max(0).tolist()},
            {"bufferView": 1, "componentType": FLOAT, "count": len(place), "type": "VEC3"},
            {"bufferView": 2, "componentType": FLOAT, "count": len(place), "type": "VEC2"},
            {"bufferView": 3, "componentType": WHOLE, "count": corners.size, "type": "SCALAR"}],
        "bufferViews": views, "buffers": [{"byteLength": len(data)}],
    }
    text = json.dumps(about).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data))
                     + struct.pack("<I4s", len(text), b"JSON") + text
                     + struct.pack("<I4s", len(data), b"BIN\0") + data)
    return path
