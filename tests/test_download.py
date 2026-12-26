import json
from types import SimpleNamespace
import shutil

import h5py
import numpy as np
import pytest

from scripts import download_gamus_samples as download
from scripts.download_gamus_samples import choose_tiles, files_for
from src.gamus_dataset import GamusHeightDataset

IDS = [f"{city}_{n:02d}_01" for city in ("DC", "NYC", "PHL") for n in range(20)]


def test_choice_takes_the_same_number_of_tiles_from_each_city():
    chosen = choose_tiles(IDS, per_city=4)
    assert len(chosen) == 12
    assert [sum(i.startswith(c) for i in chosen) for c in ("DC", "NYC", "PHL")] == [4, 4, 4]


def test_choice_is_repeatable_and_spread_over_the_city():
    chosen = [i for i in choose_tiles(IDS, per_city=4) if i.startswith("DC")]
    assert chosen == [i for i in choose_tiles(reversed(IDS), per_city=4) if i.startswith("DC")]
    # Neighbouring tiles look alike, so picking the first four would waste the download.
    assert chosen[0] == "DC_00_01" and int(chosen[-1].split("_")[1]) >= 14


def test_choice_copes_with_a_city_that_has_too_few_tiles():
    assert choose_tiles(["DC_00_01"], per_city=4) == ["DC_00_01"]


def test_every_tile_is_three_files_in_the_requested_split():
    assert files_for("DC_01_25_RGB.h5", "test") == [
        "images/test/DC_01_25_RGB.h5",
        "heights/test/DC_01_25_AGL.h5",
        "classes/test/DC_01_25_CLS.h5",
    ]


def test_new_york_photos_keep_their_own_file_name():
    assert files_for("NYC_22835_IMG.h5", "train")[:2] == [
        "images/train/NYC_22835_IMG.h5",
        "heights/train/NYC_22835_AGL.h5",
    ]


@pytest.fixture
def hub(make_tile, tmp_path, monkeypatch):
    """A stand-in for Hugging Face that serves one made-up tile and counts the requests."""
    height = np.random.default_rng(0).uniform(-3, 90, (64, 64)).astype(np.float32)
    height[0, 0], height[0, 1] = -5, np.nan
    make_tile("NYC_00001", split="train", height=height, photo_suffix="IMG")
    requests = []

    def fetch(repo, name, repo_type, revision, local_dir):
        requests.append(name)
        target = local_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        return str(shutil.copy(tmp_path / name, target))

    monkeypatch.setattr(download, "hf_hub_download", fetch)
    return requests, height


def test_a_tile_can_be_saved_into_another_split(hub, tmp_path):
    requests, height = hub
    listed = tmp_path / "tiles.json"
    listed.write_text(json.dumps({"val": ["train/NYC_00001_IMG.h5"], "note": "ignored"}))
    download.main(["--tiles", str(listed), "--out", str(tmp_path / "out")])
    sample = GamusHeightDataset(tmp_path / "out", crop_size=None, split="val")[0]
    original = GamusHeightDataset(tmp_path, crop_size=None, split="train")[0]
    assert np.array_equal(sample["image"], original["image"])
    assert np.array_equal(sample["class"], original["class"])
    # Heights are stored to the centimetre, and what was not measured stays not measured.
    assert np.array_equal(sample["mask"], original["mask"]) and not sample["mask"][0, 0, :2].any()
    keep = sample["mask"]
    assert abs(sample["height"][keep] - original["height"][keep]).max() <= 0.011
    assert sorted(requests) == sorted(files_for("NYC_00001_IMG.h5", "train"))


def test_finished_files_are_kept_and_broken_ones_fetched_again(hub, tmp_path):
    requests, _ = hub
    arguments = ("NYC_00001_IMG.h5", "train", "train", tmp_path / "out")
    download.download_tile(*arguments)
    requests.clear()
    download.download_tile(*arguments)
    assert requests == []
    broken = tmp_path / "out/heights/train/NYC_00001_AGL.h5"
    broken.write_bytes(broken.read_bytes()[:500])  # what an interrupted download leaves
    download.download_tile(*arguments)
    assert requests == ["heights/train/NYC_00001_AGL.h5"]
    with h5py.File(broken) as file:
        assert file["image"].shape == (64, 64)


def test_an_interrupted_tile_leaves_no_half_file(hub, tmp_path, monkeypatch):
    def cut_off(*_, **__):
        raise ConnectionError("cable pulled")

    monkeypatch.setattr(download, "hf_hub_download", cut_off)
    with pytest.raises(ConnectionError):
        download.download_tile("NYC_00001_IMG.h5", "train", "train", tmp_path / "out")
    assert not [p for p in (tmp_path / "out").rglob("*") if p.is_file()]


def test_no_network_is_explained_in_one_sentence(hub, tmp_path, monkeypatch):
    def cut_off(*_, **__):
        raise ConnectionError("cable pulled")

    monkeypatch.setattr(download, "hf_hub_download", cut_off)
    with pytest.raises(SystemExit, match=r"(?s)internet connection.*Run the same command again"):
        download.main(["--out", str(tmp_path / "out")])


def test_no_network_is_also_explained_while_listing_tiles(tmp_path, monkeypatch):
    class Offline(Exception):  # the hub's own connection error is not an OSError
        pass

    class Api:
        def list_repo_tree(self, *_, **__):
            raise Offline("connection refused")

    monkeypatch.setattr(download, "HfApi", Api)
    with pytest.raises(SystemExit, match=r"(?s)internet connection.*Run the same command again"):
        download.main(["--per-city", "1", "--out", str(tmp_path)])


def test_the_tiles_of_the_split_that_was_asked_for_are_listed(tmp_path, monkeypatch):
    class Api:
        def list_repo_tree(self, repo, folder, **_):
            return [SimpleNamespace(path=f"{folder}/DC_1_1_{folder.split('/')[1]}.h5")]

    done = []
    monkeypatch.setattr(download, "HfApi", Api)
    monkeypatch.setattr(download, "choose_tiles", lambda photos, count: photos)
    monkeypatch.setattr(download, "download_tile", lambda photo, *rest: done.append(photo))
    download.main(["--split", "val", "--per-city", "1", "--out", str(tmp_path)])
    assert done == ["DC_1_1_val.h5"]


def test_files_that_are_already_here_are_used_without_internet(tmp_path, monkeypatch):
    """Computing nodes of a cluster often have no internet."""
    monkeypatch.setattr(download, "hf_hub_download", lambda *a, **k: pytest.fail("internet"))
    raw, layer = tmp_path / "raw", np.full((8, 8), 3.21, np.float32)
    for name in download.files_for("DC_1_1_RGB.h5", "train"):
        (raw / name).parent.mkdir(parents=True)
        with h5py.File(raw / name, "w") as file:
            file["image"] = np.dstack([layer] * 3) if "images" in name else layer
    (tmp_path / "list.json").write_text(json.dumps({"val": ["train/DC_1_1_RGB.h5"]}))
    download.main(["--tiles", str(tmp_path / "list.json"), "--raw", str(raw),
                   "--out", str(tmp_path / "out")])
    with h5py.File(tmp_path / "out/heights/val/DC_1_1_AGL.h5") as file:
        assert np.allclose(file["image"], 3.21, atol=0.006)
    assert (raw / "images/train/DC_1_1_RGB.h5").exists()


def test_the_work_can_be_shared_among_programs(tmp_path, monkeypatch):
    done = []
    monkeypatch.setattr(download, "download_tile", lambda photo, *rest: done.append(photo))
    (tmp_path / "list.json").write_text(json.dumps({"val": [f"train/{i}.h5" for i in range(5)]}))
    for number in ("1/3", "2/3", "3/3"):
        download.main(["--tiles", str(tmp_path / "list.json"), "--part", number])
    assert sorted(done) == [f"{i}.h5" for i in range(5)]
