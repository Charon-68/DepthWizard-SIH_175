"""
Turn a photo and its height map into 3D views, with NumPy only.

Each screen column is one ray over the ground. Walking along the ray from near to far, a
point is visible only if it appears higher on the screen than everything before it.
"""

from dataclasses import dataclass

import numpy as np


WALL_METRES = 1.5  # a jump this big between neighbouring points is a wall


@dataclass
class Camera:
    x: float  # column in the photo, pixels
    y: float  # row in the photo, pixels
    altitude: float  # metres above the ground
    heading: float  # radians, 0 = north (towards row 0), clockwise
    pitch: float  # radians, positive looks down


def hillshade(height: np.ndarray, metres_per_pixel: float) -> np.ndarray:
    """Brightness from a low north-west sun. It makes roofs, walls and tree crowns readable."""
    south, east = np.gradient(np.nan_to_num(height), metres_per_pixel)
    normal = np.stack([-east, -south, np.ones_like(east)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    sun = np.array([-0.5, -0.5, 0.7]) / np.linalg.norm([-0.5, -0.5, 0.7])
    return 0.55 + 0.65 * np.clip(normal @ sun, 0, 1)


def soften(rgb: np.ndarray, radius: int = 4) -> np.ndarray:
    """Box blur. Used for walls, which a photo from above does not show."""
    size = 2 * radius + 1
    margin = (radius + 1, radius)
    total = np.pad(rgb.astype(np.float64), (margin, margin, (0, 0)), "edge").cumsum(0).cumsum(1)
    corners = (total[size:, size:] - total[:-size, size:]
               - total[size:, :-size] + total[:-size, :-size])
    return corners / size**2


def render_frame(
    rgb: np.ndarray,
    height: np.ndarray,
    camera: Camera,
    size: tuple[int, int] = (480, 270),
    metres_per_pixel: float = 0.33,
    field_of_view: float = 0.9,
    sky: tuple[int, int, int] = (13, 17, 23),
    shade: bool = True,
) -> np.ndarray:
    """Draw one [H, W, 3] uint8 view. Nothing is drawn outside the photo's edges."""
    width, rows = size
    map_rows, map_columns = height.shape
    focal = width / 2 / np.tan(field_of_view / 2)
    horizon = rows / 2 - focal * np.tan(camera.pitch)

    # Distances grow with range: fine steps nearby, coarser ones far away.
    furthest = np.hypot(map_rows, map_columns) * metres_per_pixel * 2
    steps = int(np.log(furthest) / np.log(1.003))
    distance = np.geomspace(1, furthest, steps)[:, None]

    # Where every ray is above the ground at every distance.
    side = (np.arange(width) + 0.5 - width / 2) / focal
    sin, cos = np.sin(camera.heading), np.cos(camera.heading)
    columns = camera.x + distance * (sin + side * cos) / metres_per_pixel
    lines = camera.y + distance * (-cos + side * sin) / metres_per_pixel
    column = np.floor(columns).astype(int)
    line = np.floor(lines).astype(int)
    inside = (column >= 0) & (column < map_columns) & (line >= 0) & (line < map_rows)
    column, line = np.where(inside, column, 0), np.where(inside, line, 0)

    terrain = np.nan_to_num(height)[line, column]
    screen = horizon + (camera.altitude - terrain) * focal / distance
    screen = np.where(inside, screen, np.inf)

    # The highest screen position reached so far only ever moves up, so each pixel's
    # first visible point can be found by binary search.
    reached = -np.minimum.accumulate(screen, axis=0)
    pixel_rows = np.arange(rows)
    first = np.stack(
        [np.searchsorted(reached[:, i], -(pixel_rows + 0.5)) for i in range(width)], axis=1
    )

    frame = np.empty((rows, width, 3), np.float32)
    frame[:] = sky
    # Below the photo's near edge a ray only meets ground that is not in the photo.
    entry = distance[inside.argmax(axis=0), 0]
    near_edge = horizon + camera.altitude * focal / entry
    hit = (first < steps) & (pixel_rows[:, None] + 0.5 <= near_edge)
    hit_rows, hit_columns = np.nonzero(hit)
    at = first[hit]
    source = (line[at, hit_columns], column[at, hit_columns])
    colour = rgb[source].astype(np.float32)
    if shade:
        colour = colour * hillshade(height, metres_per_pixel)[source][:, None]
        # Pixels below a roof edge show the wall, where the terrain jumps up from the point before.
        jump = terrain[at, hit_columns] - terrain[np.maximum(at - 1, 0), hit_columns]
        wall = (jump > WALL_METRES) & (hit_rows - screen[at, hit_columns] > 1)
        row, col = source
        colour[wall] = 0.6 * soften(rgb)[row[wall], col[wall]]
    frame[hit_rows, hit_columns] = colour
    return frame.clip(0, 255).astype(np.uint8)


def orbit(
    shape: tuple[int, int],
    frames: int = 48,
    metres_per_pixel: float = 0.33,
    altitude: float | None = None,
    distance: float = 0.75,
) -> list[Camera]:
    """Cameras on a circle around the middle of the photo, all looking at it."""
    rows, columns = shape
    span = max(shape) * metres_per_pixel
    radius = distance * span
    altitude = altitude if altitude is not None else 0.42 * span
    cameras = []
    for angle in np.linspace(0, 2 * np.pi, frames, endpoint=False):
        cameras.append(
            Camera(
                x=columns / 2 - np.sin(angle) * radius / metres_per_pixel,
                y=rows / 2 + np.cos(angle) * radius / metres_per_pixel,
                altitude=altitude,
                heading=angle,
                pitch=float(np.arctan2(altitude, radius)),
            )
        )
    return cameras
