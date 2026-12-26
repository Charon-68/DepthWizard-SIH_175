"""Checks of the 3D view file: what goes in comes out again, and nothing else is loaded."""

import base64
import hashlib
import io
import json
import re
import zlib
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import viewer
from src.viewer import NO_DATA, encode_heights, write_viewer

NASTY = "</script><img src=x onerror=alert(1)>.png"
SOURCES = Path(__file__).resolve().parents[1] / "viewer"


class Page(HTMLParser):
    """Collects the elements of a page and the text of its scripts."""

    def __init__(self, path):
        super().__init__()
        self.elements, self.scripts, self.title, self._open = [], {}, "", None
        self.feed(path.read_text("utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.elements.append((tag, attrs))
        self._open = attrs.get("id", "main") if tag == "script" else tag

    def handle_endtag(self, tag):
        self._open = None

    def handle_data(self, data):
        if self._open == "title":
            self.title += data
        elif self._open is not None:
            self.scripts[self._open] = self.scripts.get(self._open, "") + data

    @property
    def about(self):
        return json.loads(self.scripts["data"])

    def heights(self, index):
        """The same steps as viewer/src/data.js."""
        about = self.about
        layer = about["spread"] if index == "spread" else about["layers"][index]
        raw, shape = base64.b64decode(self.scripts[f"heights-{index}"]), about["shape"]
        if layer["packed"]:
            high, low = np.frombuffer(zlib.decompress(raw), np.uint8).reshape(2, *shape)
            numbers = np.cumsum(high.astype(np.uint16) << 8 | low, axis=1, dtype=np.uint16)
        else:
            numbers = np.frombuffer(raw, "<u2").reshape(shape)
        heights = layer["offset"] + layer["step"] * numbers.astype(np.float64)
        return np.where(numbers == NO_DATA, np.nan, heights)


@pytest.fixture
def scene():
    """A wide photo with a house, a slope and a gap."""
    rng = np.random.default_rng(3)
    heights = np.linspace(0, 6, 40 * 70).reshape(40, 70).astype(np.float32)
    heights[10:20, 30:50] += 12.5
    heights[30:35, 5:9] = np.nan
    return rng.integers(0, 255, (40, 70, 3), np.uint8), heights


def write(tmp_path, scene, layers=None, title="A town", pixel=(0.25, 0.25), **more):
    rgb, heights = scene
    path = write_viewer(tmp_path / "view.html", rgb, layers or {"Estimate": heights}, pixel, title,
                        **{"absolute": False, **more})
    return path, Page(path)


def test_heights_come_back_within_the_step(tmp_path, scene):
    reference = scene[1] + 200
    _, page = write(tmp_path, scene, {"Estimate": scene[1], "Reference": reference})
    for index, heights in enumerate((scene[1], reference)):
        back = page.heights(index)
        assert np.array_equal(np.isnan(back), np.isnan(heights))
        assert np.nanmax(np.abs(back - heights)) <= page.about["layers"][index]["step"] / 2 + 1e-5


@pytest.mark.parametrize("span, finest", [(3, 0.01), (600, 0.01), (5000, 0.08)])
def test_step_follows_the_range(span, finest):
    heights = np.linspace(-40, span - 40, 50_000).reshape(100, 500)
    numbers, scale = encode_heights(heights)
    assert scale["step"] <= finest
    assert numbers.max() < NO_DATA
    assert np.abs(scale["offset"] + scale["step"] * numbers - heights).max() <= scale["step"] * 0.51


def test_flat_and_relative_maps():
    numbers, scale = encode_heights(np.full((4, 5), 7.0), known_scale=False)
    assert scale["step"] > 0 and np.all(scale["offset"] + scale["step"] * numbers == 7)
    small = np.linspace(0, 1e-3, 20).reshape(4, 5)  # tiny numbers without a unit stay apart
    assert len(np.unique(encode_heights(small, known_scale=False)[0])) == 20


def test_infinite_counts_as_missing():
    numbers, _ = encode_heights(np.array([[1.0, np.inf], [np.nan, -np.inf]]))
    assert (numbers == NO_DATA).tolist() == [[False, True], [True, True]]


def test_large_maps_are_packed(tmp_path, scene, monkeypatch):
    monkeypatch.setattr(viewer, "PACK_ABOVE", 100)
    _, page = write(tmp_path, scene)
    assert page.about["layers"][0]["packed"]
    back = page.heights(0)
    assert np.array_equal(np.isnan(back), np.isnan(scene[1]))
    assert np.nanmax(np.abs(back - scene[1])) <= 0.0011


def test_text_from_files_stays_text(tmp_path, scene):
    more = {"notes": [NASTY, "[[heights]]", "a & b"], "credits": [NASTY], "datum": NASTY,
            "scores": {NASTY: np.float32(1.5), "MAE": float("nan")}}
    path, page = write(tmp_path, scene, title=NASTY, **more)
    (tmp_path / "clean").mkdir()
    clean = write(tmp_path / "clean", scene)[1]
    assert [tag for tag, _ in page.elements] == [tag for tag, _ in clean.elements]
    assert page.title == page.about["title"] == NASTY
    assert page.about["notes"] == more["notes"] and page.about["datum"] == NASTY
    assert page.about["scores"] == {NASTY: 1.5, "MAE": None}
    assert not any(name.startswith("on") for _, attrs in page.elements for name in attrs)


def test_one_file_that_loads_nothing(tmp_path, scene):
    path, page = write(tmp_path, scene)
    assert list(tmp_path.iterdir()) == [path]
    for tag, attrs in page.elements:
        assert tag not in ("base", "iframe", "object", "embed")
        for name in ("src", "href", "srcset", "action", "data", "poster"):
            assert attrs.get(name, "#").startswith(("#", "data:")), (tag, attrs)
    policy = next(a["content"] for t, a in page.elements if a.get("http-equiv"))
    assert policy == ("default-src 'none'; img-src data: blob:; font-src data:; "
                      "style-src 'unsafe-inline'; script-src 'unsafe-inline'")
    assert not re.search(r"url\((?!data:|#|\")|@import", page.scripts["style"])
    assert not re.search(r"\b(fetch|XMLHttpRequest|WebSocket|importScripts)\((['\"`])http",
                         page.scripts["main"])


def test_flood_tool_has_names_and_a_warning(tmp_path, scene):
    _, page = write(tmp_path, scene)
    named = {a["id"]: (tag, a) for tag, a in page.elements if "id" in a}
    assert named["flood"][0] == "button" and named["flood"][1]["aria-pressed"] == "false"
    assert "hidden" in named["water"][1]  # nothing about water before somebody asks for it
    slider = named["water-level"][1]
    assert slider["type"] == "range" and slider["aria-describedby"] == "water-limits"
    assert "water-level" in [a.get("for") for tag, a in page.elements if tag == "label"]
    assert named["water-said"][1]["role"] == "status"
    assert "An illustration, not a forecast." in page.scripts["main"]


def test_landing_tool_has_names_and_a_warning(tmp_path, scene):
    _, page = write(tmp_path, scene)
    named = {a["id"]: (tag, a) for tag, a in page.elements if "id" in a}
    assert named["land"][0] == "button" and named["land"][1]["aria-pressed"] == "false"
    assert "hidden" in named["landing"][1]
    labels = [a.get("for") for tag, a in page.elements if tag == "label"]
    for slider in ("landing-width", "landing-slope"):
        assert named[slider][1]["type"] == "range" and slider in labels
        assert named[slider][1]["aria-describedby"] == "landing-limits"
    assert named["landing-said"][1]["role"] == "status"
    assert "not a clearance to land" in viewer.TEMPLATE.read_text("utf-8")


def test_photo_keeps_its_place(tmp_path, scene, monkeypatch):
    def photo(page):
        address = next(a["src"] for _, a in page.elements if a.get("id") == "photo")
        return Image.open(io.BytesIO(base64.b64decode(address.split(",")[1])))

    assert photo(write(tmp_path, scene)[1]).size == (70, 40)
    monkeypatch.setattr(viewer, "WIDEST_PHOTO", 35)
    assert photo(write(tmp_path, scene)[1]).size == (35, 20)


def test_photo_and_heights_have_the_same_left_and_top(tmp_path, scene):
    rgb = np.zeros((40, 70, 3), np.uint8)
    rgb[:15, :20] = 255
    page = write(tmp_path, (rgb, scene[1]))[1]
    address = next(a["src"] for _, a in page.elements if a.get("id") == "photo")
    shown = np.array(Image.open(io.BytesIO(base64.b64decode(address.split(",")[1]))))
    assert np.abs(shown.astype(int) - rgb).max() < 60  # JPEG changes a little at the edges


def test_layers_scale_and_datum(tmp_path, scene):
    layers = {"Estimate": scene[1], "Reference": np.full((40, 70), np.nan),
              "Elevation model": scene[1] * 0}
    about = write(tmp_path, scene, layers, pixel=(0.5, 0.3), absolute=True, datum="sea")[1].about
    assert [layer["name"] for layer in about["layers"]] == ["Estimate", "Elevation model"]
    assert about["pixel"] == [0.5, 0.3] and about["absolute"] and about["datum"] == "sea"
    assert write(tmp_path, scene, pixel=None)[1].about["pixel"] is None


def test_the_page_knows_how_wrong_each_height_may_be(tmp_path, scene):
    """Not one of the layers: nobody wants to fly over it or flood it."""
    spread = np.where(np.isfinite(scene[1]), 0.5 + scene[1] / 4, np.nan)
    _, page = write(tmp_path, scene, spread=spread)
    assert [layer["name"] for layer in page.about["layers"]] == ["Estimate"]
    back = page.heights("spread")
    assert np.array_equal(np.isnan(back), np.isnan(spread))
    assert np.nanmax(np.abs(back - spread)) <= 0.0011
    assert write(tmp_path, scene)[1].about["spread"] is None
    with pytest.raises(ValueError, match="uncertainty"):
        write(tmp_path, scene, spread=spread[:5])


@pytest.mark.parametrize("change", [
    {"layers": {"Reference": np.zeros((40, 70))}}, {"layers": {"Estimate": np.zeros((70, 40))}},
    {"layers": {"Estimate": np.full((40, 70), np.nan)}}, {"pixel": (0.0, 1.0)},
    {"pixel": (np.nan, 1.0)}])
def test_wrong_input_is_refused(tmp_path, scene, change):
    with pytest.raises(ValueError):
        write(tmp_path, scene, **change)


def test_wrong_photo_is_refused(tmp_path, scene):
    with pytest.raises(ValueError, match="uint8"):
        write(tmp_path, (scene[0] / 255.0, scene[1]))


def test_committed_page_is_up_to_date():
    """After a change in viewer/src run `npm run build` in viewer/ and commit the result."""
    mark = hashlib.sha256()
    names = sorted(p.name for p in (SOURCES / "src").iterdir() if not p.name.startswith("."))
    for name in ["build.mjs", "package-lock.json", *(f"src/{name}" for name in names)]:
        mark.update((SOURCES / name).read_bytes())
    page = viewer.TEMPLATE.read_text("utf-8")
    assert re.search(r"built from (\w+)", page)[1] == mark.hexdigest()
    assert "Permission is hereby granted" in page and "SIL OPEN FONT LICENSE" in page
