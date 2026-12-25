import pytest
import torch

from src.networks import NETWORKS, build, parameter_groups, predict

SMALL = {"unet": {"width": 8}, "resnet34": {}, "depth-anything": {}}


@pytest.fixture(scope="module", params=NETWORKS)
def network(request):
    torch.manual_seed(0)
    return build(request.param, pretrained=None, **SMALL[request.param]).eval()


def test_every_network_gives_one_height_per_pixel_and_never_below_zero(network):
    side = network.multiple * 8
    with torch.no_grad():
        height = network(torch.rand(2, 3, side, side + network.multiple))
    assert height.shape == (2, 1, side, side + network.multiple)
    assert height.min() >= 0


def test_every_part_that_should_learn_gets_a_gradient(network):
    network.zero_grad()
    network(torch.rand(1, 3, network.multiple * 8, network.multiple * 8)).sum().backward()
    without = [n for n, p in network.named_parameters() if p.requires_grad and p.grad is None]
    assert without == []


def test_pretrained_parts_learn_more_slowly(network):
    groups = parameter_groups(network, lr=1e-3, pretrained_lr=1e-5)
    rates = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert len(rates) == sum(p.requires_grad for p in network.parameters())
    slow = {id(p) for p in network.pretrained_parameters()}
    assert all((rate == 1e-5) == (key in slow) for key, rate in rates.items())


class Ramp(torch.nn.Module):
    """Knows only its own window: gives the photo's red channel times ten."""

    multiple = 14

    def __init__(self):
        super().__init__()
        self.anything = torch.nn.Parameter(torch.zeros(1))
        self.seen = []

    def forward(self, image):
        self.seen.append(tuple(image.shape[-2:]))
        return image[:, :1] * 10


@pytest.mark.parametrize("shape", [(30, 500), (300, 300), (97, 211), (1, 1), (14, 700)])
def test_windows_join_without_seams_for_any_shape(shape):
    image, model = torch.rand(3, *shape), Ramp()
    height = predict(model, image, window=140, overlap=42)
    assert height.shape == shape
    assert torch.allclose(height, image[0] * 10, atol=1e-4)
    assert all(h % 14 == 0 and w % 14 == 0 and max(h, w) <= 140 for h, w in model.seen)


def test_flip_averaging_keeps_the_picture_the_right_way_round():
    image = torch.rand(3, 60, 90)
    assert torch.allclose(predict(Ramp(), image, window=140, flips=True), image[0] * 10, atol=1e-4)


def test_unknown_network_names_the_choices():
    with pytest.raises(ValueError, match="resnet34"):
        build("resnet99")
