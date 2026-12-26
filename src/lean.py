"""
Put leaning buildings upright.

A satellite that looks from the side sees a roof beside the place where the house stands: the
taller the house, the further away. With the height of every pixel and the lean of the photo, each
thing can be moved back over its foot. The ground that a house covered was not photographed. It is
marked, and takes the height of the ground behind it.
"""

from dataclasses import dataclass

import numpy as np

STEP = 0.5  # pixels that the line of sight moves between two looks
JUMP = 1.0  # metres: a larger step along the line of sight is a wall that hides what is behind it
TALLEST = 600.0  # metres above ground. More than this is a height above the sea


@dataclass
class Upright:
    height: np.ndarray  # [H, W] metres above ground, seen from straight above
    seen: np.ndarray  # [H, W] False where the ground was hidden behind something
    rows: np.ndarray  # [H, W] the pixel of the photo that shows each place
    columns: np.ndarray

    def take(self, layer: np.ndarray) -> np.ndarray:
        """Move another layer of the same photo in the same way, for example its colours."""
        return layer[self.rows, self.columns]


def straighten(height: np.ndarray, lean: tuple[float, float]) -> Upright:
    """
    height  metres above ground for each pixel of the photo, NaN where unknown
    lean    pixels that a top lies down and across from its foot, per metre of height
    """
    rows, columns = np.indices(height.shape)
    amount, top = float(np.hypot(*lean)), float(np.nanmax(height, initial=0))
    if top > TALLEST:
        raise ValueError("straightening needs heights above ground")
    if amount * top < STEP:
        return Upright(height, np.ones(height.shape, bool), rows, columns)

    # A thing of height z over a place is seen at place + lean * z. So look there for every z from
    # the top down. The first z at which the photo really shows that height is what stands there.
    step = STEP / amount
    found = np.zeros(height.shape, bool)
    at_row, at_column = rows.copy(), columns.copy()
    for z in np.arange(np.ceil(top / step), -1, -1) * step:
        r = np.clip(np.rint(rows + lean[0] * z).astype(int), 0, height.shape[0] - 1)
        c = np.clip(np.rint(columns + lean[1] * z).astype(int), 0, height.shape[1] - 1)
        fits = ~found & (np.abs(height[r, c] - z) <= step / 2 + JUMP)
        at_row[fits], at_column[fits] = r[fits], c[fits]
        found |= fits

    seen = found.copy()
    # Hidden ground: go on in the direction of the lean, away from the house that hides it.
    toward = np.array(lean) / amount
    for distance in range(1, int(np.ceil(amount * top)) + 2):
        if found.all():
            break
        r = np.rint(rows + toward[0] * distance).astype(int)
        c = np.rint(columns + toward[1] * distance).astype(int)
        inside = (r >= 0) & (r < height.shape[0]) & (c >= 0) & (c < height.shape[1])
        r, c = np.where(inside, r, rows), np.where(inside, c, columns)
        fits = ~found & inside & seen[r, c]
        at_row[fits], at_column[fits] = at_row[r[fits], c[fits]], at_column[r[fits], c[fits]]
        found |= fits
    return Upright(np.where(found, height[at_row, at_column], np.nan), seen, at_row, at_column)
