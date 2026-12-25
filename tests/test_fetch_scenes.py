"""The scene downloader, offline, with tiny synthetic rasters."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts import fetch_scenes as f

SCENE = dict(
    name="toy",
    source="ch",
    landscape="urban",
    split="train",
    region="ZH",
    x=2600500.0,
    y=1200500.0,
    size_m=40,
    pixel_m=0.5,
    files={
        "photo": ["swissimage-dop10_2024_2600-1200_0.1_2056.tif"],
        "dsm": ["swisssurface3d-raster_2023_2600-1200_0.5_2056_5728.tif"],
        "dtm": ["swissalti3d_2025_2600-1200_0.5_2056_5728.tif"],
    },
)


def save(path, data, transform, crs="EPSG:2056", nodata=None, overviews=()):
    data = np.asarray(data)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype=data.dtype,
        count=len(data),
        height=data.shape[1],
        width=data.shape[2],
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)
        if overviews:
            dst.build_overviews(overviews, rasterio.enums.Resampling.average)
    return str(path)


def test_grid_is_centred_and_needs_whole_pixels():
    transform, h, w = f.scene_grid(SCENE)
    assert (h, w) == (80, 80)
    assert f.grid_bounds((transform, h, w)) == (2600480, 1200480, 2600520, 1200520)
    with pytest.raises(ValueError):
        f.scene_grid(SCENE | {"size_m": 40.2})


def test_photo_is_averaged_not_sampled_and_infrared_is_dropped(tmp_path):
    fine = np.zeros((4, 200, 200), "uint8")
    fine[0, ::2] = 200  # stripes much finer than the target pixel average to 100
    fine[3] = 255  # near infrared
    path = save(tmp_path / "p.tif", fine, from_origin(0, 20, 0.1, 0.1))
    data, covered = f.to_grid(
        [f.read_part(path, (0, 0, 20, 20), 1.0)], "EPSG:2056", (from_origin(0, 20, 1, 1), 20, 20)
    )
    assert data.shape == (3, 20, 20) and covered == pytest.approx(1)
    assert (abs(data[0].astype(int) - 100) <= 1).all() and not data[1:].any()


def test_overview_stays_twice_as_fine_as_the_target(tmp_path):
    path = save(
        tmp_path / "p.tif",
        np.zeros((3, 512, 512), "uint8"),
        from_origin(0, 51.2, 0.1, 0.1),
        overviews=[2, 4, 8],
    )
    assert f.read_part(path, (0, 0, 51.2, 51.2), 0.5)[1].a == pytest.approx(0.2)
    assert f.read_part(path, (0, 0, 51.2, 51.2), 0.1)[1].a == pytest.approx(0.1)


def test_strips_join_exactly_and_a_failed_read_is_retried(tmp_path, monkeypatch):
    data = np.random.default_rng(0).integers(0, 255, (3, 50, 40), "uint8")
    path = save(tmp_path / "p.tif", data, from_origin(0, 50, 1, 1))
    monkeypatch.setattr(f, "STRIP", 16)
    monkeypatch.setattr(f.time, "sleep", lambda _: None)
    part, transform, _ = f.read_part(path, (5, 3, 35, 47), 1)
    np.testing.assert_array_equal(part, data[:, 3:47, 5:35])
    assert (transform.c, transform.f) == (5, 47)

    opened, calls = rasterio.open, []

    def flaky(*args, **options):
        calls.append(args)
        if len(calls) < 3:
            raise rasterio.errors.RasterioIOError("line dropped")
        return opened(*args, **options)

    monkeypatch.setattr(f.rasterio, "open", flaky)
    np.testing.assert_array_equal(
        f.read_part(path, (5, 3, 35, 47), 1)[0], part
    )  # the first opening fails twice
    calls.clear()
    with pytest.raises(rasterio.errors.RasterioIOError):
        f.with_file(path, {}, lambda src: src.read(1), tries=2)


def test_two_tiles_join_without_a_seam_and_a_gap_is_noticed(tmp_path):
    ramp = np.arange(40, dtype="float32")[None, None].repeat(20, 1)
    left = save(tmp_path / "l.tif", ramp[:, :, :20], from_origin(0, 10, 0.5, 0.5), nodata=-9999)
    right = save(tmp_path / "r.tif", ramp[:, :, 20:], from_origin(10, 10, 0.5, 0.5), nodata=-9999)
    grid = from_origin(0, 10, 1, 1), 10, 20
    parts = [f.read_part(p, f.grid_bounds(grid), 1) for p in (left, right)]
    data, covered = f.to_grid(parts, "EPSG:2056", grid)
    assert covered == pytest.approx(1)
    np.testing.assert_allclose(data[0, 0], np.arange(20) * 2 + 0.5)
    np.testing.assert_allclose(f.to_grid(parts[::-1], "EPSG:2056", grid)[0], data)
    assert f.to_grid(parts[:1], "EPSG:2056", grid)[1] == pytest.approx(0.5)
    assert f.read_part(left, (100, 0, 110, 10), 1) is None


def test_missing_heights_never_leak_into_the_average(tmp_path):
    heights = np.full((1, 20, 20), 500, "float32")
    heights[0, :4, :4] = f.NODATA  # two whole target cells each way
    heights[0, 10, 10] = f.NODATA  # one fine cell only: the rest of that target cell still counts
    path = save(tmp_path / "h.tif", heights, from_origin(0, 10, 0.5, 0.5), nodata=f.NODATA)
    data, _ = f.to_grid(
        [f.read_part(path, (0, 0, 10, 10), 1)], "EPSG:2056", (from_origin(0, 10, 1, 1), 10, 10)
    )
    assert (
        (data[0, :2, :2] == f.NODATA).all()
        and (data == f.NODATA).sum() == 4
        and data[0, 5, 5] == 500
    )


def test_ign_request_lands_on_native_pixels(monkeypatch):
    asked = {}

    def fake(url):
        asked.update(dict(f.urllib.parse.parse_qsl(url.split("?")[1])))
        with rasterio.io.MemoryFile() as memory:
            size = int(asked["WIDTH"])
            with memory.open(
                driver="GTiff", dtype="float32", count=1, height=size, width=size
            ) as dst:
                dst.write(np.ones((1, size, size), "float32"))
            return memory.read()

    monkeypatch.setattr(f, "http_get", fake)
    (data, transform, _), _ = f.ign_map("L", (1000, 2000, 1600, 2600), 0.5, 0.25, 1)
    west, south, east, north = map(float, asked["BBOX"].split(","))
    assert (west, south, east, north) == (999.75, 1999.75, 1600.25, 2600.25)
    assert data.shape == (1, 1201, 1201) and transform.c == west and transform.f == north
    f.ign_map("L", (1000, 2000, 1600, 2600), 0.5, 0.0, 1)
    assert asked["WIDTH"] == "1200"
    with pytest.raises(ValueError):
        f.ign_map("L", (0, 0, 3000, 3000), 0.5, 0.25, 1)


def test_dem_tile_names():
    assert f.dem_tile_url(8, 47).endswith("Copernicus_DSM_COG_10_N47_00_E008_00_DEM.tif")
    assert f.dem_tile_url(-1, -3).endswith("Copernicus_DSM_COG_10_S03_00_W001_00_DEM.tif")


def toy_world(tmp_path, monkeypatch, dem_offset):
    """Sources served from disk: a tilted plain with one 20 m block, DEM = plain + offset."""
    size = 1000
    scene = SCENE | {"size_m": size, "pixel_m": 5.0}
    east = np.arange(200) * 5.0 + 2.5
    ground = (400 + 0.05 * east)[None, None].repeat(200, 1).astype("float32")
    surface = ground.copy()
    surface[0, 90:110, 90:110] += 20
    corner = from_origin(2600000, 1201000, 5, 5)
    files = {
        "photo": save(tmp_path / "photo.tif", np.full((3, 200, 200), 90, "uint8"), corner),
        "dsm": save(tmp_path / "dsm.tif", surface, corner, nodata=-9999),
        "dtm": save(tmp_path / "dtm.tif", ground, corner, nodata=-9999),
    }
    tile = from_origin(7 - 0.5 / 3600, 47 + 0.5 / 3600, 1 / 3600, 1 / 3600)
    rows, cols = np.mgrid[0:3600, 0:3600]
    lon, lat = (
        tile.c + (cols[100:300, 1500:1700] + 0.5) / 3600,
        tile.f - (rows[100:300, 1500:1700] + 0.5) / 3600,
    )
    x, _ = rasterio.warp.transform("EPSG:4326", "EPSG:2056", lon.ravel(), lat.ravel())
    dem = np.zeros((1, 3600, 3600), "float32")
    dem[0, 100:300, 1500:1700] = 400 + 0.05 * (np.reshape(x, (200, 200)) - 2600000) + dem_offset
    files["dem"] = save(tmp_path / "dem.tif", dem, tile, "EPSG:4326")
    read, opened = f.read_part, rasterio.open
    monkeypatch.setattr(
        f,
        "read_part",
        lambda path, *a: read(
            next(
                files[k]
                for k, mark in dict(
                    photo="swissimage", dsm="surface3d", dtm="alti3d", dem="Copernicus"
                ).items()
                if mark in path
            ),
            *a,
        ),
    )
    monkeypatch.setattr(
        f.rasterio,
        "open",
        lambda path, *a, **k: opened(files["dem"] if "Copernicus" in str(path) else path, *a, **k),
    )
    monkeypatch.setattr(f, "geoid_height", lambda name, *_: 47.7 if "egm08" in name else 47.2)
    monkeypatch.setattr(
        f, "http_json", lambda *_, **__: {"results": [{"featureId": "20240607_1_2"}]}
    )
    return scene


def test_whole_scene_is_written_measured_and_resumable(tmp_path, monkeypatch):
    # LV95 (2600000, 1200000) is Bern, 7.44 E 46.95 N: tile N46 E007
    scene = toy_world(tmp_path, monkeypatch, dem_offset=-0.5)
    out = tmp_path / "out"
    assert "MB" in f.fetch_scene(scene, out)
    record = json.loads((out / "toy" / "scene.json").read_text())
    with (
        rasterio.open(out / "toy" / "photo.tif") as photo,
        rasterio.open(out / "toy" / "dsm.tif") as dsm,
        rasterio.open(out / "toy" / "dtm.tif") as dtm,
        rasterio.open(out / "toy" / "dem.tif") as dem,
    ):
        assert photo.transform == dsm.transform == dtm.transform and photo.crs == dsm.crs == dtm.crs
        assert photo.dtypes == ("uint8",) * 3 and dsm.dtypes == dtm.dtypes == dem.dtypes == (
            "float32",
        )
        height = dsm.read(1) - dtm.read(1)
        assert height.max() == pytest.approx(20, abs=0.02) and (height > 10).sum() == 400
        inner = rasterio.warp.transform_bounds(dsm.crs, dem.crs, *dsm.bounds)
        cell = dem.res[0]
        assert dem.bounds.left <= inner[0] - 3 * cell and dem.bounds.right >= inner[2] + 3 * cell
        assert dem.bounds.bottom <= inner[1] - 3 * cell and dem.bounds.top >= inner[3] + 3 * cell
    check = record["quality"]["dem_check"]
    assert check["dem_minus_dsm_median_open_ground_m"] == pytest.approx(-0.5, abs=0.1)
    assert record["height_system"]["egm2008_minus_national_predicted_m"] == pytest.approx(-0.5)
    assert record["dates"]["photo_year"] == [2024] and record["dates"]["lidar_year"] == [2023]
    assert record["dates"]["photo_possible_flight_days"] == ["2024-06-07"]
    assert not list(out.glob(".*"))
    before = (out / "toy" / "dsm.tif").stat().st_mtime_ns
    assert f.fetch_scene(scene, out) == "already there"
    assert (out / "toy" / "dsm.tif").stat().st_mtime_ns == before
    assert "MB" in f.fetch_scene(scene | {"split": "val"}, out)  # a changed entry is fetched again


def test_a_failure_leaves_no_finished_folder(tmp_path, monkeypatch):
    scene = toy_world(tmp_path, monkeypatch, 0)
    monkeypatch.setattr(f, "write_tif", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        f.fetch_scene(scene, tmp_path / "out")
    assert not (tmp_path / "out" / "toy").exists()


def test_scene_lists_keep_training_validation_and_test_apart():
    swiss, french = (
        json.loads(n.read_text()) for n in f.LISTS
    )
    assert {s["source"] for s in swiss} == {"ch"} and {s["split"] for s in swiss} == {
        "train",
        "val",
    }
    assert {s["source"] for s in french} == {"fr"} and {s["split"] for s in french} == {"test"}
    regions = {
        split: {s["region"] for s in swiss if s["split"] == split} for split in ("train", "val")
    }
    assert not regions["train"] & regions["val"]
    names = [s["name"] for s in swiss + french]
    assert len(names) == len(set(names))
    for a in swiss:
        for b in swiss:
            if a["split"] == "train" and b["split"] == "val":
                assert np.hypot(a["x"] - b["x"], a["y"] - b["y"]) > 3000, (a["name"], b["name"])


def test_corsica_has_its_own_height_system(tmp_path, monkeypatch):
    corte = {"source": "fr", "x": 1207500, "y": 6155100}
    assert (
        f.source_of(corte)["geoid"] == "fr_ign_RAC23.tif"
        and "IGN78" in f.source_of(corte)["heights"]
    )
    assert f.source_of(corte | {"x": 1050000})["geoid"] == "fr_ign_RAF20.tif"
    assert f.source_of({"source": "ch", "x": 2682500})["heights"].startswith("LN02")
    save(
        tmp_path / "g.tif",
        np.full((1, 10, 10), 50, "float32"),
        from_origin(0, 10, 1, 1),
        crs="EPSG:4326",
    )
    opened = rasterio.open
    monkeypatch.setattr(f.rasterio, "open", lambda path, **k: opened(tmp_path / "g.tif", **k))
    assert f.geoid_height("g.tif", 5, 5) == 50
    with pytest.raises(ValueError, match="does not cover"):
        f.geoid_height("g.tif", 12, 5)


def test_swiss_surface_and_ground_come_from_the_same_flight():
    """swissALTI3D appears 1 to 3 years after the flight; older editions give false heights."""
    for scene in json.loads(f.LISTS[0].read_text()):
        photo, dsm, dtm = (int(scene["files"][k][0].split("_")[1]) for k in ("photo", "dsm", "dtm"))
        assert abs(photo - dsm) <= 3
        # Geneva: no newer edition yet; checked by eye, kept for its true orthophotos
        # the 2019 and 2020 editions still hold older flights
        same = dtm >= 2021 and 1 <= dtm - dsm <= 3
        assert same or scene["name"].startswith("ch_urban_geneve"), scene["name"]
