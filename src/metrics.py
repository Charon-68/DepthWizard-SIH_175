"""Height errors in metres, over every valid pixel of every tile."""

import math

import torch

# GAMUS class ids: 0 other, 1 ground, 2 low vegetation, 3 building, 4 water, 5 road, 6 tree
BUILDING = 3
TREE = 6


class HeightMetrics:
    """
    MAE and RMSE, plus RMSE on buildings and on trees alone.

    About half of the pixels are flat ground, so the overall error can look good while
    every building is wrong. That is why buildings and trees are also scored separately.
    """

    GROUPS = {"all": None, "buildings": BUILDING, "trees": TREE}

    def __init__(self):
        self.count = dict.fromkeys(self.GROUPS, 0)
        self.absolute = dict.fromkeys(self.GROUPS, 0.0)
        self.squared = dict.fromkeys(self.GROUPS, 0.0)

    def update(self, prediction, height, mask, classes) -> None:
        for group, class_id in self.GROUPS.items():
            keep = mask if class_id is None else mask & (classes == class_id)
            error = (prediction[keep] - height[keep]).double()
            self.count[group] += error.numel()
            self.absolute[group] += error.abs().sum().item()
            self.squared[group] += error.square().sum().item()

    def _rmse(self, group: str) -> float:
        count = self.count[group]
        return math.sqrt(self.squared[group] / count) if count else math.nan

    def compute(self) -> dict[str, float]:
        count = self.count["all"]
        return {
            "MAE": self.absolute["all"] / count if count else math.nan,
            "RMSE": self._rmse("all"),
            "RMSE buildings": self._rmse("buildings"),
            "RMSE trees": self._rmse("trees"),
        }


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
