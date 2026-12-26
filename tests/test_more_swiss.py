import json

from scripts import more_swiss


def test_places_near_the_validation_scenes_are_left_out():
    keep_out = [(2612500, 1267500)]
    places = more_swiss.places(400, seed=0, keep_out=keep_out)
    assert len(places) == 400 == len(set(places))
    assert all(x % 1000 == 500 and y % 1000 == 500 for x, y in places)
    assert all(max(abs(x - a), abs(y - b)) >= 3000 for x, y in places for a, b in keep_out)
    assert places == more_swiss.places(400, seed=0, keep_out=keep_out)
    assert places[:100] == more_swiss.places(100, seed=0, keep_out=keep_out)


def test_a_scene_takes_photo_and_laser_of_close_years():
    """A house built between the two would teach something wrong."""
    years = {"photo": [2018, 2024], "dsm": [2019], "dtm": [2015, 2020]}
    assert more_swiss.closest_years(years) == {"photo": 2018, "dsm": 2019, "dtm": 2020}
    assert more_swiss.closest_years({"photo": [2024], "dsm": [2019], "dtm": [2019]}) is None
    assert more_swiss.closest_years({"photo": [2024], "dsm": [], "dtm": [2019]}) is None


def test_the_list_can_be_read_by_fetch_scenes(tmp_path, monkeypatch):
    monkeypatch.setattr(more_swiss, "years_at", lambda x, y: {
        "photo": [2021], "dsm": [2020], "dtm": [2020]} if x % 2000 == 500 else {
        "photo": [2021], "dsm": [], "dtm": [2020]})
    more_swiss.main(["--count", "5", "--out", str(tmp_path / "more.json")])
    scenes = json.loads((tmp_path / "more.json").read_text("utf-8"))
    assert len(scenes) == 5 and len({s["name"] for s in scenes}) == 5
    scene = scenes[0]
    square = f"{scene['x'] // 1000}-{scene['y'] // 1000}"
    assert scene["split"] == "train" and scene["source"] == "ch"
    assert scene["files"] == {
        "photo": [f"swissimage-dop10_2021_{square}_0.1_2056.tif"],
        "dsm": [f"swisssurface3d-raster_2020_{square}_0.5_2056_5728.tif"],
        "dtm": [f"swissalti3d_2020_{square}_0.5_2056_5728.tif"]}
