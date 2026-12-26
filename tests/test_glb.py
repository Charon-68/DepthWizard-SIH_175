import io
import json
import struct

import numpy as np
import pytest
from PIL import Image

from src.glb import write_glb


def read(path):
    """The parts of a binary glTF, read by the rules of the format."""
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw)
    assert (magic, version, length) == (b"glTF", 2, len(raw))
    size, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON" and size % 4 == 0
    about = json.loads(raw[20:20 + size])
    data_size, kind = struct.unpack_from("<I4s", raw, 20 + size)
    data = raw[28 + size:]
    assert kind == b"BIN\0" and data_size == len(data) and data_size % 4 == 0
    assert about["buffers"][0]["byteLength"] <= len(data)

    def part(view):
        view = about["bufferViews"][view]
        return data[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]

    def values(accessor):
        a = about["accessors"][accessor]
        kind = {5126: "<f4", 5125: "<u4"}[a["componentType"]]
        found = np.frombuffer(part(a["bufferView"]), kind)
        return found.reshape(a["count"], {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]])

    mesh = about["meshes"][0]["primitives"][0]
    image = Image.open(io.BytesIO(part(about["images"][0]["bufferView"])))
    names = mesh["attributes"]
    return {"about": about, "image": image, "corners": values(mesh["indices"]).reshape(-1, 3),
            "place": values(names["POSITION"]), "normal": values(names["NORMAL"]),
            "photo": values(names["TEXCOORD_0"]),
            "bounds": about["accessors"][names["POSITION"]]}


@pytest.fixture
def scene():
    rgb = np.zeros((40, 60, 3), np.uint8)
    rgb[:20], rgb[20:] = (200, 30, 30), (30, 30, 200)
    heights = np.full((40, 60), 900.0, np.float32)
    heights[5:15, 10:30] = 912
    return rgb, heights


def test_the_file_has_the_true_size_and_starts_at_the_lowest_place(tmp_path, scene):
    found = read(write_glb(tmp_path / "a.glb", *scene, (0.5, 2.0)))
    size = np.ptp(found["place"], axis=0)
    assert size.tolist() == [59 * 2.0, 12, 39 * 0.5]  # between the middles of the outer pixels
    assert found["place"][:, 1].min() == 0
    assert found["about"]["asset"]["extras"]["height_of_zero"] == 900
    assert found["bounds"]["min"] == found["place"].min(0).tolist()
    assert found["bounds"]["max"] == found["place"].max(0).tolist()


def test_east_is_right_north_is_away_and_faces_look_up(tmp_path, scene):
    found = read(write_glb(tmp_path / "a.glb", *scene, (0.5, 0.5)))
    roof = found["place"][found["place"][:, 1] == 12]
    assert roof[:, 0].mean() < 0 and roof[:, 2].mean() < 0  # west and north of the middle
    a, b, c = (found["place"][found["corners"][:, i]] for i in range(3))
    assert (np.cross(b - a, c - a)[:, 1] > 0).all()
    assert np.allclose(np.linalg.norm(found["normal"], axis=1), 1, atol=1e-5)
    assert (found["normal"][:, 1] > 0).all()


def test_each_point_takes_its_colour_from_its_own_pixel(tmp_path, scene):
    found = read(write_glb(tmp_path / "a.glb", *scene, (0.5, 0.5)))
    image = np.asarray(found["image"])
    assert image.shape == (40, 60, 3)
    across, down = (found["photo"] * (60, 40)).astype(int).T
    north = found["place"][:, 2] < -2
    assert (image[down[north], across[north], 0] > 150).all()
    assert (image[down[~north & (found["place"][:, 2] > 2)], 0, 2] > 150).all()


def test_gaps_stay_open(tmp_path, scene):
    rgb, heights = scene
    heights[25:35, 40:50] = np.nan
    found = read(write_glb(tmp_path / "a.glb", rgb, heights, (0.5, 0.5)))
    assert np.isfinite(found["place"]).all() and np.isfinite(found["normal"]).all()
    assert len(found["corners"]) == 2 * (39 * 59 - 11 * 11)
    assert found["corners"].max() < len(found["place"]) == 40 * 60 - 100


def test_a_large_photo_gets_a_coarser_net_of_the_same_size(tmp_path):
    heights = np.random.default_rng(0).random((300, 500), np.float32)
    rgb = np.zeros((300, 500, 3), np.uint8)
    found = read(write_glb(tmp_path / "a.glb", rgb, heights, (1.0, 1.0), most=20_000))
    assert 10_000 < len(found["corners"]) <= 20_000
    size = np.ptp(found["place"], axis=0)
    assert abs(size[0] - 499) <= 4 and abs(size[2] - 299) <= 4


def test_nothing_known_is_refused(tmp_path, scene):
    with pytest.raises(ValueError, match="no heights"):
        write_glb(tmp_path / "a.glb", scene[0], scene[1] * np.nan, (1, 1))
