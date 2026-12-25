import pytest
import torch

from src.model import HeightUNet, masked_loss, predict_height


def test_output_is_one_height_per_pixel_and_never_negative():
    model = HeightUNet(width=8)
    out = model(torch.rand(2, 3, 64, 96))
    assert out.shape == (2, 1, 64, 96)
    assert (out >= 0).all()


@pytest.mark.parametrize("shape", [(64, 64), (50, 77)])
def test_photos_of_any_size_can_be_predicted(shape):
    height = predict_height(HeightUNet(width=8), torch.rand(3, *shape))
    assert height.shape == shape


def test_loss_ignores_masked_pixels_and_their_gradient():
    prediction = torch.zeros(1, 1, 1, 3, requires_grad=True)
    height = torch.tensor([[[[2.0, float("nan"), -5.0]]]])
    loss = masked_loss(prediction, height, torch.tensor([[[[True, False, False]]]]))
    loss.backward()
    assert torch.isfinite(loss)
    assert prediction.grad[0, 0, 0].tolist()[1:] == [0, 0]


def test_loss_of_a_batch_with_nothing_measured_is_zero():
    prediction = torch.ones(1, 1, 2, 2, requires_grad=True)
    loss = masked_loss(prediction, torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2, dtype=bool))
    loss.backward()
    assert loss.item() == 0 and prediction.grad.abs().sum() == 0


def test_it_can_learn_a_simple_scene():
    torch.manual_seed(0)
    image = torch.rand(4, 3, 32, 32) * 0.2
    image[:, 0, 8:24, 8:24] = 1.0  # a red roof
    height = torch.zeros(4, 1, 32, 32)
    height[:, :, 8:24, 8:24] = 12.0
    mask = torch.ones_like(height, dtype=torch.bool)
    model = HeightUNet(width=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    first = masked_loss(model(image), height, mask).item()
    for _ in range(60):
        optimizer.zero_grad()
        loss = masked_loss(model(image), height, mask)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.2 * first
