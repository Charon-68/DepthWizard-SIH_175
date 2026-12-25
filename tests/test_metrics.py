import numpy as np
import pytest
import torch

from src.metrics import BUILDING, TREE, HeightMetrics


def test_masked_pixels_do_not_count():
    height = torch.tensor([[1.0, 2.0, -5.0]])
    metrics = HeightMetrics()
    metrics.update(torch.tensor([[2.0, 4.0, 99.0]]), height, height >= 0, torch.ones(1, 3))
    result = metrics.compute()
    assert result["MAE"] == pytest.approx(1.5)
    assert result["RMSE"] == pytest.approx(np.sqrt(2.5))


def test_buildings_and_trees_are_also_scored_alone():
    height = torch.zeros(1, 4)
    metrics = HeightMetrics()
    metrics.update(torch.tensor([[3.0, 3.0, 5.0, 0.0]]), height, height >= 0,
                   torch.tensor([[BUILDING, BUILDING, TREE, 1]]))
    result = metrics.compute()
    assert result["RMSE buildings"] == pytest.approx(3)
    assert result["RMSE trees"] == pytest.approx(5)


def test_tiles_are_pooled_by_pixel_not_averaged():
    metrics = HeightMetrics()
    for error, count in ((1.0, 1), (4.0, 3)):
        zeros = torch.zeros(1, count)
        metrics.update(zeros + error, zeros, zeros >= 0, zeros)
    assert metrics.compute()["MAE"] == pytest.approx(13 / 4)


def test_a_class_that_never_appears_is_reported_as_missing():
    metrics = HeightMetrics()
    metrics.update(torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2).bool(), torch.ones(1, 2))
    assert np.isnan(metrics.compute()["RMSE trees"])
