"""The exporter of the website: what it packs must be what the program found."""

import json
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.height_model import HeightModel
from website.export import Listener, Pack, colours, gain, sky
from website.shrink import read_layer, shrink

SCENES = json.loads((Path(__file__).parents[1] / "website/scenes.json").read_text("utf-8"))


def unpacked(pack: Pack, name: str) -> np.ndarray:
    where = pack.where[name]
    data = b"".join(pack.parts)[where["from"] : where["from"] + where["bytes"]]
    return np.frombuffer(zlib.decompress(data), np.uint8).reshape(where["shape"])


def test_heights_come_back_to_the_millimetre_and_gaps_stay_gaps():
    heights = np.array([[812.123, 812.9], [np.nan, 840.5]], np.float32)
    pack = Pack()
    pack.picture("first", np.zeros((3, 3)))
    pack.heights("surface", heights)
    high, low = unpacked(pack, "surface").astype(int)
    number, where = high * 256 + low, pack.where["surface"]
    assert number[1, 0] == 0
    back = where["low"] + (number - 1) * where["step"]
    assert np.nanmax(np.abs(back - heights)[number > 0]) < 1e-3


def test_an_open_field_sees_the_whole_sky_and_the_foot_of_a_wall_about_half():
    heights = np.zeros((60, 60), np.float32)
    assert np.allclose(sky(heights, 1.0), 1)
    heights[:, 30:] = 50
    seen = sky(heights, 1.0)
    assert 0.4 < seen[30, 29] < 0.7
    assert seen[30, 45] > 0.99


def test_dark_photos_are_lifted_more_than_bright_ones():
    dark, bright = (Image.new("RGB", (20, 20), (level,) * 3) for level in (90, 200))
    assert gain(dark) > gain(bright) >= 0.8


class Talking(torch.nn.Module):
    """A network whose patches say in which part of the photo they lie."""

    multiple, sees_sharpness = 14, False

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.backbone = torch.nn.Identity()
        self.network = SimpleNamespace(backbone=self.backbone)

    def everything(self, image, sharpness=None):
        rows, columns = (side // 14 for side in image.shape[-2:])
        mean = torch.nn.functional.adaptive_avg_pool2d(image, (rows, columns))[0]
        said = mean.permute(1, 2, 0).reshape(1, -1, 3).repeat(1, 1, 4)
        self.backbone(said[None])
        return {
            "height": image[:, :1],
            "kinds": image * image.new_tensor([9, 0, 0])[:, None, None],
        }


def test_patches_and_kinds_lie_where_they_were_seen():
    model = HeightModel(Talking(), 0.5, "talking")
    image = torch.zeros(3, 700, 900)
    image[:, :, 450:] = 1
    listener = Listener(model)
    model.look(image, 0.5)
    places = listener.places((700, 900), (0.5, 0.5))
    assert len(places) == len(listener.windows) > 1
    patches, kinds, kept = colours(listener, places, (700, 900))
    left, right = patches[:, :420].mean((0, 1)), patches[:, 480:].mean((0, 1))
    assert np.abs(left - right).max() > 0.8
    assert kinds[:, 500:, 0].min() > 0.9 and kinds[:, :400, 0].max() < 0.4
    assert kept > 0.99
    # Two colours differ in one way only. The other ways must stay grey, not show rounding noise.
    assert np.sort(np.ptp(patches, axis=(0, 1)))[1] < 0.01


def test_a_photo_of_one_colour_gives_plain_grey_and_no_gaps():
    model = HeightModel(Talking(), 0.5, "talking")
    listener = Listener(model)
    model.look(torch.full((3, 700, 900), 0.5), 0.5)
    patches, _, kept = colours(listener, listener.places((700, 900), (0.5, 0.5)), (700, 900))
    assert np.allclose(patches, 0.5, atol=0.01)
    assert kept == 1


def test_the_same_photo_always_gets_the_same_colours():
    model = HeightModel(Talking(), 0.5, "talking")
    image = torch.rand(3, 50, 65).repeat_interleave(14, 1).repeat_interleave(14, 2)
    listener = Listener(model)
    model.look(image, 0.5)
    places = listener.places(image.shape[1:], (0.5, 0.5))
    first, *others = (colours(listener, places, image.shape[1:])[0] for _ in range(6))
    assert all(np.array_equal(first, other) for other in others)


def test_each_place_names_its_source_and_licence():
    for name, scene in SCENES.items():
        assert "CC BY" in scene["credit"] or "swisstopo" in scene["credit"], name
        assert "NC" not in scene["credit"], f"{name} may not be published"


def test_light_files_keep_the_heights_and_leave_out_what_follows_from_the_rest(tmp_path):
    rng = np.random.default_rng(0)
    above = rng.uniform(0, 30, (40, 60))
    coarse, low = rng.uniform(100, 300, (40, 60)), rng.uniform(0, 5, (40, 60))
    laser = above + 200
    laser[3, 4] = np.nan
    pack = Pack()
    made = {"above": above, "surface": above + coarse - low, "coarse": coarse, "low": low}
    for name, values in {**made, "laser": laser}.items():
        pack.heights(name, values)
    pack.picture("sky", rng.uniform(0, 1, (40, 60)))
    (tmp_path / "layers.bin").write_bytes(b"".join(pack.parts))
    Image.fromarray(rng.integers(0, 255, (90, 90, 3), np.uint8)).save(tmp_path / "photo.webp")
    (tmp_path / "scene.json").write_text(json.dumps({"layers": pack.where, "title": "x"}))
    shrink(tmp_path)
    shrink(tmp_path)  # a second time changes nothing
    about = json.loads((tmp_path / "scene.json").read_text())
    assert about["layers"] == pack.where  # the full files stay as they are
    light, packed = about["light"], (tmp_path / "light.bin").read_bytes()
    assert "surface" not in light["layers"]
    for name, values in (("above", above), ("coarse", coarse), ("laser", laser)):
        np.testing.assert_allclose(read_layer(packed, light["layers"][name]), values, atol=0.0075)
    assert light["layers"]["sky"]["shape"] == [20, 30]
    assert light["bytes"] == len(packed) + (tmp_path / "light.webp").stat().st_size
    # Phones draw every second row and column, so they get no more than that.
    phone, packed = about["phone"], (tmp_path / "phone.bin").read_bytes()
    np.testing.assert_allclose(
        read_layer(packed, phone["layers"]["above"]), above[::2, ::2], atol=0.0075
    )
    assert phone["layers"]["sky"]["shape"] == [10, 15]
    assert phone["bytes"] < light["bytes"]
