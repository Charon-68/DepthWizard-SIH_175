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


def test_far_away_things_do_not_change_a_height():
    """Version 1 normalised over the whole photo: a tower at one end raised the other end."""
    model = build("resnet34").eval()
    strip = torch.rand(1, 3, 64, 2048)
    changed = strip.clone()
    changed[..., 1792:] = 1
    with torch.inference_mode():
        before, after = model(strip), model(changed)
    assert torch.allclose(before[..., :256], after[..., :256], atol=1e-4)
    assert not torch.allclose(before[..., 1792:], after[..., 1792:], atol=1e-2)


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


def test_odd_shapes_are_padded_and_cut_back():
    image, model = torch.rand(3, 61, 90), Ramp()
    assert torch.allclose(predict(model, image), image[0] * 10, atol=1e-4)
    assert model.seen == [(70, 98)]


def test_flip_averaging_keeps_the_picture_the_right_way_round():
    image = torch.rand(3, 60, 90)
    assert torch.allclose(predict(Ramp(), image, flips=True), image[0] * 10, atol=1e-4)


def test_unknown_network_names_the_choices():
    with pytest.raises(ValueError, match="resnet34"):
        build("resnet99")
