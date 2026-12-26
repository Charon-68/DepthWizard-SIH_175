import json
from pathlib import Path

import pytest
import torch

from src import da3, networks
from src.networks import NETWORKS, build, examine, parameter_groups, predict

SMALL = {"unet": {"width": 8}, "resnet34": {}, "depth-anything": {}}
assert set(SMALL) < set(NETWORKS)  # the larger ones are tested in miniature below


@pytest.fixture(scope="module", params=SMALL)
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


# The larger networks in miniature: the same parts and names, small enough for a test.
TINY = {
    "depth-anything-base": {"hidden": 24, "heads": 2, "layers": 4, "taken": (1, 2, 3, 4),
                            "neck": (8, 12, 16, 16), "fusion": 16},
    "da3-mono-large": {"hidden": 24, "heads": 2, "layers": 4, "taken": (1, 2, 3, 4),
                       "neck": (8, 12, 16, 16), "fusion": 16},
    "da3-base": {"hidden": 32, "heads": 2, "layers": 6, "taken": (2, 4, 5, 6),
                 "neck": (8, 12, 16, 16), "fusion": 16, "alternates_from": 2},
}
EXTRAS = {"bins": 16, "kinds": True, "lean": True, "sees_sharpness": True, "spread": True}


@pytest.fixture(params=TINY)
def tiny(request, monkeypatch):
    monkeypatch.setitem(networks.SHAPES, request.param, TINY[request.param])
    torch.manual_seed(0)
    return request.param


def test_larger_networks_give_heights_and_every_part_learns(tiny):
    network = build(tiny)
    height = network(torch.rand(2, 3, 56, 70))
    assert height.shape == (2, 1, 56, 70) and height.min() >= 0
    height.sum().backward()
    assert [n for n, p in network.named_parameters() if p.requires_grad and p.grad is None] == []
    assert 0 < len(network.pretrained_parameters()) < len(list(network.parameters()))


def test_with_all_extras_every_answer_has_its_shape(tiny):
    network = build(tiny, **EXTRAS)
    image, sharpness = torch.rand(2, 3, 56, 70), torch.tensor([0.5, 4.0])
    found = network.everything(image, sharpness)
    assert found["height"].shape == found["spread"].shape == (2, 1, 56, 70)
    assert found["bins"].shape == (2, 16, 56, 70) and found["kinds"].shape == (2, 3, 56, 70)
    assert found["lean"].shape == (2, 2) and found["spread"].min() > 0
    assert torch.equal(found["height"], network(image, sharpness))
    sum(value.sum() for value in found.values()).backward()
    assert [n for n, p in network.named_parameters() if p.requires_grad and p.grad is None] == []


def test_height_steps_reach_from_the_ground_to_the_tallest_towers():
    steps = networks.height_steps(64)
    assert steps[0] == 0 and steps[-1] == pytest.approx(300)
    assert steps[1] < 0.4 and (steps.diff() > 0).all() and (steps.diff().diff() > 0).all()


def test_a_height_is_split_between_its_two_nearest_steps():
    steps = networks.height_steps(32)
    height = torch.tensor([0.0, 0.05, 7.3, 88.0, 300.0, 900.0]).reshape(1, 1, 2, 3)
    share = networks.steps_share(height, steps)
    assert share.shape == (1, 32, 2, 3) and torch.allclose(share.sum(1), torch.ones(1, 2, 3))
    back = (share * steps[None, :, None, None]).sum(1)
    assert torch.allclose(back.flatten(), height.clamp(max=300).flatten(), atol=1e-3)
    assert ((share > 0).sum(1) <= 2).all()


def test_a_new_network_does_not_yet_care_about_sharpness_but_can_learn_to():
    """So the pretrained knowledge is not disturbed at the start."""
    network = build("depth-anything", sees_sharpness=True).eval()
    image = torch.rand(1, 3, 56, 56)
    sharp, coarse = (network(image, torch.tensor([s])) for s in (0.5, 8.0))
    assert torch.equal(sharp, coarse)
    with torch.no_grad():
        network.sharpness[-1].weight.fill_(0.1)
    assert not torch.equal(network(image, torch.tensor([0.5])),
                           network(image, torch.tensor([8.0])))


@pytest.mark.parametrize("name", ["da3-base", "da3-mono-large"])
def test_published_da3_names_fill_every_part_of_the_network(name):
    """Uses the list of names and shapes of the real files, without their gigabytes."""
    listed = json.loads((Path(__file__).parent / "da3_names.json").read_text("utf-8"))[name]
    published = {key: torch.empty(shape, device="meta") for key, shape in listed.items()}
    with torch.device("meta"):
        network = build(name)
    renamed = da3.rename(published, network.shape)
    expected = {k: v.shape for k, v in network.network.state_dict().items()}
    missing = {k for k in expected.keys() - renamed.keys()
               if "mask_token" not in k and "layers.0.residual_layer1" not in k}
    assert missing == set() and renamed.keys() <= expected.keys()
    assert all(renamed[k].shape == expected[k] for k in renamed)


def test_da3_predicts_distance_so_its_last_layer_is_turned_around():
    """Tall things are near the camera. Without the sign they would start as holes."""
    published = {"model.head.scratch.output_conv2.2.weight": torch.ones(2, 32, 1, 1),
                 "model.head.scratch.output_conv2.2.bias": torch.tensor([3.0, 5.0])}
    renamed = da3.rename(published, networks.SHAPES["da3-base"])
    assert torch.equal(renamed["head.conv3.weight"], -torch.ones(1, 32, 1, 1))
    assert torch.equal(renamed["head.conv3.bias"], torch.tensor([-3.0]))


def test_turning_by_position_keeps_lengths_and_depends_on_distance_only():
    """Rotary positions: how much two places attend to each other depends on their offset."""
    torch.manual_seed(1)
    a, b = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def product(first, second):
        places = [torch.tensor([p], dtype=torch.float32) for p in (first, second)]
        return float((da3.turn(a, places[0]) * da3.turn(b, places[1])).sum())
    assert product((3, 4), (5, 9)) == pytest.approx(product((13, 24), (15, 29)), abs=1e-4)
    assert product((3, 4), (5, 9)) != pytest.approx(product((3, 4), (9, 5)), abs=1e-2)
    assert float(da3.turn(a, torch.tensor([[7.0, 2.0]])).norm()) == pytest.approx(float(a.norm()))


class Leaning(torch.nn.Module):
    """Gives the red channel as height and says that everything leans to the right."""

    multiple = 14
    sees_sharpness = True

    def __init__(self):
        super().__init__()
        self.anything = torch.nn.Parameter(torch.zeros(1))
        self.told = []

    def everything(self, image, sharpness=None):
        self.told.append(sharpness)
        side = image[:, 1].mean((1, 2))  # not the same for both, so that averages show
        return {"height": image[:, :1] * 10, "lean": torch.stack([side * 0 + 0.1, side], 1),
                "bins": image}


def test_flips_turn_the_lean_back_and_raw_scores_are_left_out():
    class Mirror(Leaning):
        def everything(self, image, sharpness=None):
            found = super().everything(image, sharpness)
            right = image[:, 1, :, -1].mean() - image[:, 1, :, 0].mean()  # changes sign
            found["lean"] = torch.stack([torch.tensor([0.1]), right[None]], 1)
            return found
    image = torch.zeros(3, 28, 28)
    image[1] = torch.linspace(0, 1, 28)
    found = examine(Mirror(), image, flips=True, sharpness=2.0)
    assert found.keys() == {"height", "lean"}
    assert torch.allclose(found["lean"], torch.tensor([0.1, 1.0]))


def test_the_sharpness_reaches_the_network():
    network = Leaning()
    examine(network, torch.rand(3, 28, 28), sharpness=3.0)
    assert network.told[0].tolist() == [3.0]


def test_no_code_is_fetched_from_the_internet_when_training_begins(tmp_path):
    """The library would swap in downloaded parts, and compute nodes are offline."""
    build("depth-anything").network.save_pretrained(tmp_path)
    network = build("depth-anything", tmp_path)
    assert not network.network.use_kernels
