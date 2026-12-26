import json
import signal

import h5py
import numpy as np
import pytest
import torch

from scripts import train
from src import networks
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel
from src.networks import build


@pytest.fixture
def tiles(make_tile):
    """Bright squares are 12 m tall, dark ground is 0 m: easy to learn."""
    for i in range(4):
        tall = np.zeros((160, 160), bool)
        tall[20 * i:20 * i + 60, 40:110] = True
        rgb = np.where(tall[..., None], 230, 40).astype(np.uint8).repeat(3, -1)
        for split in ("train", "val"):
            root = make_tile(f"DC_0{i}_01", split=split, size=160, rgb=rgb,
                             height=np.where(tall, 12, 0).astype(np.float32))
    return root


def run(tiles, out, *more):
    return train.main([
        "--data", str(tiles), "--out", str(out), "--network", "unet", "--width", "8",
        "--crop", "64", "--batch", "2", "--device", "cpu", "--workers", "0", "--blur", "0",
        "--validate-every", "1000", *more])


def test_training_learns_an_easy_scene(tiles, tmp_path):
    run(tiles, tmp_path / "run", "--steps", "60", "--lr", "3e-3")
    history = json.loads((tmp_path / "run/history.json").read_text("utf-8"))
    scores = json.loads((tmp_path / "run/val_scores.json").read_text("utf-8"))
    assert history[-1]["RMSE"] < 4  # always guessing the mean gives 5.4
    assert len(scores["tiles"]) == 4


def test_a_stopped_run_resumes_to_the_same_weights(tiles, tmp_path):
    options = ("--steps", "8", "--save-every", "3")
    run(tiles, tmp_path / "whole", *options)
    with pytest.raises(SystemExit, match="Run the same command again"):
        run(tiles, tmp_path / "parts", *options, "--stop-after", "5")
    run(tiles, tmp_path / "parts", *options)
    whole, parts = (HeightModel.load(tmp_path / n / "model.safetensors", "cpu")
                    for n in ("whole", "parts"))
    for a, b in zip(whole.network.parameters(), parts.network.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_the_saved_weights_are_the_averaged_ones(tiles, tmp_path):
    """The training itself does not look at the average. Only what is saved may differ."""
    slow, last = [], []
    for average, found in (("0.999", slow), ("0", last)):
        run(tiles, tmp_path / average, "--steps", "6", "--average", average)
        found += HeightModel.load(tmp_path / average / "model.safetensors",
                                  "cpu").network.parameters()
    assert max(float((a - b).abs().max()) for a, b in zip(slow, last, strict=True)) > 1e-4


def test_resuming_with_other_settings_is_refused(tiles, tmp_path):
    with pytest.raises(SystemExit):
        run(tiles, tmp_path / "run", "--steps", "8", "--save-every", "2", "--stop-after", "4")
    with pytest.raises(SystemExit, match="lr"):
        run(tiles, tmp_path / "run", "--steps", "8", "--lr", "0.5")


def test_a_finished_run_is_not_overwritten(tiles, tmp_path):
    run(tiles, tmp_path / "run", "--steps", "2")
    before = (tmp_path / "run/model.safetensors").read_bytes()
    with pytest.raises(SystemExit, match="finished"):
        run(tiles, tmp_path / "run", "--steps", "2", "--seed", "1")
    assert (tmp_path / "run/model.safetensors").read_bytes() == before


def test_model_file_keeps_weights_and_description(tmp_path):
    model = HeightModel(build("unet", width=8).eval(), pixel=0.5, options={"width": 8},
                        name="unet", notes={"steps": 7})
    model.save(tmp_path / "m.safetensors")
    again = HeightModel.load(tmp_path / "m.safetensors", "cpu")
    assert again.pixel == 0.5 and again.name == "unet" and again.notes == {"steps": 7}
    photo = torch.rand(3, 70, 90)
    change = (model.heights(photo, 0.5) - again.heights(photo, 0.5)).abs()
    assert change.mean() < 0.01 and change.max() < 0.1  # metres, from storing half precision


class Red(torch.nn.Module):
    """A stand-in network that gives the red channel times ten, and notes what it was shown."""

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
    image, model = torch.rand(3, *shape), HeightModel(Red(), 0.5, "red")
    height = model.heights(image, 0.5, window=140, overlap=42)
    assert height.shape == shape
    assert torch.allclose(height, image[0] * 10, atol=1e-4)
    assert all(h % 14 == 0 and w % 14 == 0 and max(h, w) <= 140 for h, w in model.network.seen)


def test_a_coarse_photo_is_enlarged_window_by_window():
    """Enlarging a whole photo first took 7 GB for a common satellite scene."""
    ramp = torch.linspace(0, 1, 300)[None, None].expand(3, 200, 300)
    model = HeightModel(Red(), 0.5, "red")
    steps = []
    height = model.heights(ramp, 2.5, window=140, overlap=42, tell=steps.append)
    assert torch.allclose(height, ramp[0] * 10, atol=0.05)
    assert max(max(shape) for shape in model.network.seen) <= 140 and len(model.network.seen) > 90
    assert steps == sorted(steps) and steps[-1] == 1


def test_pixels_that_are_not_square_are_made_square_for_the_network():
    model = HeightModel(Red(), 0.5, "red")
    model.heights(torch.rand(3, 100, 100), (0.5, 1.0))
    assert model.network.seen == [(112, 210)]  # 100 and 200, padded to multiples of 14


def test_every_tile_is_scored_at_its_own_pixel_size(make_tile):
    root = make_tile("CH_1", split="val")
    for kind, suffix in (("images", "RGB"), ("heights", "AGL"), ("classes", "CLS")):
        with h5py.File(root / kind / "val" / f"CH_1_{suffix}.h5", "a") as file:
            file["image"].attrs["metres_per_pixel"] = 1.0
    model = HeightModel(Red(), 0.5, "red")
    train.score(model, GamusHeightDataset(root, crop_size=None, split="val"))
    assert model.network.seen == [(140, 140)]  # 64 m are 128 pixels of 0.5 m, padded


def test_a_run_that_hit_the_time_limit_gets_the_same_time_again(tiles, tmp_path, monkeypatch):
    """It used to stop again after a single step, for ever."""
    now = iter(range(0, 10**6, 60))  # every look at the clock is a minute later
    monkeypatch.setattr(train.time, "time", lambda: next(now))
    steps = []
    for _ in range(2):
        with pytest.raises(SystemExit, match="Stopped at step"):
            run(tiles, tmp_path / "run", "--steps", "50", "--minutes", "5")
        saved = torch.load(tmp_path / "run/unfinished.pt", weights_only=True)
        steps.append(saved["step"])
    assert steps[1] >= 2 * steps[0] > 2


@pytest.mark.parametrize("pixel", [0.1, 0.33, 0.5, 1.7])
def test_heights_come_back_at_the_size_of_the_photo(pixel):
    model = HeightModel(build("unet", width=8).eval(), pixel=0.5, options={"width": 8},
                        name="unet")
    assert model.heights(torch.rand(3, 75, 130), pixel).shape == (75, 130)


def test_a_damaged_model_file_is_explained(tmp_path):
    path = tmp_path / "m.safetensors"
    path.write_bytes(b"this is not a model")
    with pytest.raises(ValueError, match="not a DepthWizard model"):
        HeightModel.load(path, "cpu")


def test_large_errors_count_more_with_a_wide_huber():
    truth, mask = torch.zeros(1, 1, 8, 8), torch.ones(1, 1, 8, 8, dtype=torch.bool)
    small, large = truth + 1, truth + 10
    ratio = [train.height_loss(large, truth, mask, d) / train.height_loss(small, truth, mask, d)
             for d in (1.0, 10.0)]
    assert ratio[0] < 25 < 90 < ratio[1]


def test_slope_loss_prefers_a_sharp_wall_and_ignores_missing_pixels():
    truth = torch.zeros(1, 1, 16, 16)
    truth[..., 8:] = 10
    ramp = torch.linspace(0, 10, 16).expand(1, 1, 16, 16)
    mask = torch.ones_like(truth, dtype=torch.bool)
    assert train.slope_loss(truth, truth, mask) == 0
    assert train.slope_loss(ramp, truth, mask) > 0.3
    broken = truth.clone()
    broken[..., 3:5] = 1e4
    mask[..., 3:5] = False
    assert train.slope_loss(truth, torch.where(mask, truth, broken), mask) == 0


@pytest.mark.parametrize("damage", ["nan", "missing part"])
def test_a_model_file_with_bad_weights_is_refused(tmp_path, damage):
    """Weights that are not numbers would give a height map of nothing, without any message."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "model.safetensors"
    HeightModel(build("unet", width=8), 0.5, "unet", {"width": 8}).save(path)
    with safe_open(path, "pt") as file:
        weights, about = {n: file.get_tensor(n) for n in file.keys()}, file.metadata()  # noqa: SIM118
    name = next(iter(weights))
    if damage == "nan":
        weights[name][0] = float("nan")
    else:
        del weights[name]
    save_file(weights, path, metadata=about)
    with pytest.raises(ValueError, match="damaged"):
        HeightModel.load(path, "cpu")


def test_a_batch_in_two_pieces_teaches_the_same(tiles, tmp_path):
    """Half the memory. The pieces have different numbers of measured pixels, which must count."""
    height = tiles / "heights/train/DC_00_01_AGL.h5"
    with h5py.File(height, "r+") as file:
        file["image"][:, :100] = -5
    run(tiles, tmp_path / "whole", "--steps", "4", "--batch", "4")
    run(tiles, tmp_path / "pieces", "--steps", "4", "--batch", "4", "--pieces", "2")
    whole, pieces = (HeightModel.load(tmp_path / n / "model.safetensors", "cpu")
                     for n in ("whole", "pieces"))
    change = torch.cat([(a - b).abs().flatten() for a, b in zip(
        whole.network.parameters(), pieces.network.parameters(), strict=True)])
    # Adam turns rounding into a small step where a slope is almost zero, in a few weights.
    assert change.max() < 1e-3 and (change > 1e-4).float().mean() < 0.001


def test_pieces_are_refused_when_the_network_mixes_photos_of_a_batch(tiles, tmp_path):
    with pytest.raises(SystemExit, match="pieces"):
        run(tiles, tmp_path / "run", "--steps", "2", "--pieces", "2", "--network", "resnet34")


TINY = {"hidden": 24, "heads": 2, "layers": 4, "taken": (1, 2, 3, 4), "neck": (8, 12, 16, 16),
        "fusion": 16}
EVERYTHING = ("--network", "depth-anything-base", "--crop", "56", "--lr", "3e-3", "--bins", "32",
              "--kinds", "0.2", "--lean", "0.5", "--sees-sharpness", "--coarsest", "4",
              "--blur", "0.5")


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setitem(networks.SHAPES, "depth-anything-base", TINY)


@pytest.fixture
def leaning_tiles(tiles):
    for path in (tiles / "images").rglob("*.h5"):
        with h5py.File(path, "a") as file:
            file["image"].attrs["lean"] = [0.0, 1.0]  # 0.25 m to the right for each metre
    for path in (tiles / "classes").rglob("*.h5"):
        with h5py.File(path, "a") as file:
            file["image"][:] = 255
            file["image"][:80] = 3
    return tiles


def test_a_model_with_all_extras_trains_and_can_be_loaded_again(leaning_tiles, tmp_path, tiny):
    run(leaning_tiles, tmp_path / "run", *EVERYTHING, "--steps", "20")
    model = HeightModel.load(tmp_path / "run/model.safetensors", "cpu")
    assert model.options == {"bins": 32, "kinds": True, "lean": True, "sees_sharpness": True}
    found = model.look(torch.rand(3, 90, 130), 0.5)
    assert found.keys() == {"height", "lean"} and found["height"].shape == (90, 130)
    assert found["lean"].shape == (2,)


def test_the_history_tells_each_part_of_the_loss(leaning_tiles, tmp_path, tiny):
    run(leaning_tiles, tmp_path / "run", *EVERYTHING, "--steps", "12", "--slope", "0.5")
    last = json.loads((tmp_path / "run/history.json").read_text("utf-8"))[-1]
    assert last["parts"].keys() == {"height", "slope", "bins", "kinds", "lean"}
    assert all(np.isfinite(value) and value > 0 for value in last["parts"].values())


def test_photos_without_lean_or_classes_do_not_disturb(tiles, tmp_path, tiny):
    for path in (tiles / "classes").rglob("*.h5"):
        with h5py.File(path, "a") as file:
            file["image"][:] = 255
    run(tiles, tmp_path / "run", *EVERYTHING, "--steps", "3")
    last = json.loads((tmp_path / "run/history.json").read_text("utf-8"))[-1]
    assert last["parts"]["lean"] == last["parts"]["kinds"] == 0 and np.isfinite(last["RMSE"])


def test_step_loss_prefers_the_right_height_and_ignores_missing_pixels():
    steps = networks.height_steps(32)
    height, mask = torch.full((1, 1, 4, 4), 12.0), torch.ones(1, 1, 4, 4, dtype=torch.bool)
    right = networks.steps_share(height, steps).clamp(min=1e-6).log()
    wrong = networks.steps_share(height + 20, steps).clamp(min=1e-6).log()
    good, bad = (train.steps_loss(s, height, mask, steps) for s in (right, wrong))
    assert good < 1 < bad
    height[..., 0], mask[..., 0] = 90, False
    assert train.steps_loss(right, height, mask, steps) == pytest.approx(float(good))


def test_the_spread_is_learned_alone_and_leaves_the_heights_as_they_were(tiles, tmp_path, tiny):
    run(tiles, tmp_path / "first", *EVERYTHING, "--steps", "4")
    start = tmp_path / "first/model.safetensors"
    run(tiles, tmp_path / "second", "--start", str(start), "--only-spread", "--steps", "30",
        "--lr", "1e-2", "--crop", "56")
    before, after = (HeightModel.load(tmp_path / n / "model.safetensors", "cpu")
                     for n in ("first", "second"))
    photo = torch.rand(3, 56, 70)
    found = after.look(photo, 0.5)
    assert torch.equal(found["height"], before.look(photo, 0.5)["height"])
    assert found["spread"].shape == (56, 70) and found["spread"].min() > 0
    assert after.name == "depth-anything-base" and after.options["spread"] is True


def test_the_best_spread_is_the_size_of_the_error():
    truth, guess = torch.zeros(1, 1, 50, 50), torch.full((1, 1, 50, 50), 4.0)
    mask = torch.ones_like(truth, dtype=torch.bool)
    losses = [float(train.spread_loss(torch.full_like(truth, s), guess, truth, mask))
              for s in (1.0, 3.0, 4.0, 5.0, 9.0)]
    assert min(losses) == losses[2]


def test_going_on_from_a_model_keeps_what_it_knows(tiles, tmp_path):
    run(tiles, tmp_path / "first", "--steps", "60", "--lr", "3e-3")
    first = json.loads((tmp_path / "first/history.json").read_text("utf-8"))[-1]["RMSE"]
    run(tiles, tmp_path / "second", "--start", str(tmp_path / "first/model.safetensors"),
        "--steps", "1", "--lr", "1e-6")
    second = json.loads((tmp_path / "second/history.json").read_text("utf-8"))[-1]["RMSE"]
    assert second == pytest.approx(first, abs=0.05)


def test_a_cluster_that_ends_the_job_does_not_lose_the_work(tiles, tmp_path, monkeypatch):
    """A batch system sends a warning signal before it stops a job for good."""
    real, calls = train.height_loss, []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 3:
            signal.raise_signal(signal.SIGTERM)  # os.kill would end the tests on Windows
        return real(*args)
    monkeypatch.setattr(train, "height_loss", interrupted)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit, match="Stopped at step 3"):
        run(tiles, tmp_path / "run", "--steps", "50")
    assert torch.load(tmp_path / "run/unfinished.pt", weights_only=True)["step"] == 3
    assert signal.getsignal(signal.SIGTERM) == before


def test_shares_are_read_and_checked(tiles, tmp_path):
    assert train.options(["--shares", "CH=2,OMA=0.5"]).shares == {"CH": 2.0, "OMA": 0.5}
    with pytest.raises(SystemExit):
        train.options(["--shares", "CH:2"])


def test_half_precision_learns_too(tiles, tmp_path, tiny):
    """The same path that a cluster GPU uses, here on the processor."""
    run(tiles, tmp_path / "run", *EVERYTHING, "--steps", "3", "--half")
    assert np.isfinite(json.loads((tmp_path / "run/history.json").read_text("utf-8"))[-1]["RMSE"])


def test_look_joins_all_answers_over_windows():
    class Extra(Red):
        sees_sharpness = True

        def everything(self, image, sharpness=None):
            self.told = float(sharpness)
            return {"height": self(image), "spread": self(image) / 5,
                    "lean": image.new_tensor([[0.1, -0.2]])}
    image, model = torch.rand(3, 150, 200), HeightModel(Extra(), 0.5, "extra")
    found = model.look(image, 1.5, window=140, overlap=42)
    assert found["height"].shape == found["spread"].shape == (150, 200)
    assert torch.allclose(found["spread"] * 5, found["height"], atol=1e-4)
    assert torch.allclose(found["lean"], torch.tensor([0.1, -0.2])) and model.network.told == 1.5
    assert torch.equal(found["height"], model.heights(image, 1.5, window=140, overlap=42))
    model.look(image, 0.1)
    assert model.network.told == 0.5  # finer detail is lost when the photo is shrunk to 0.5 m


def test_the_loss_is_computed_in_full_precision(tiles, tmp_path, monkeypatch):
    """Short numbers near 40 m are 0.25 m apart, which would blur the loss."""
    real, seen = train.height_loss, set()

    def watched(guess, *rest):
        seen.add(guess.dtype)
        return real(guess, *rest)
    monkeypatch.setattr(train, "height_loss", watched)
    run(tiles, tmp_path / "run", "--steps", "2", "--half")
    assert seen == {torch.float32}


def test_a_network_that_no_longer_learns_is_not_trained_to_the_end(tiles, tmp_path, monkeypatch):
    """Run C4 answered 0 m everywhere after 140 of 1,880 steps, and nothing said so."""
    class Dead(networks.PlainUNet):
        def forward(self, image):
            return super().forward(image) * 0

    monkeypatch.setattr(train, "build", lambda name, pretrained=None, **options: Dead(**options))
    with pytest.raises(SystemExit, match="no longer learns.*lower --lr"):
        run(tiles, tmp_path / "run", "--steps", "200")
    assert not (tmp_path / "run/model.safetensors").exists()
