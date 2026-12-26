"""The local web app, over real HTTP, with a tiny model and no internet."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import rasterio

from scripts import app
from src import terrain
from src.height_model import HeightModel
from src.networks import build
from src.pipeline import LARGE_SHAPES, WITH_BUILDINGS
from tests.test_photo import picture, write_tiff


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(terrain, "copernicus_address",
                        lambda name: "/vsicurl/http://127.0.0.1:9/none.tif")
    monkeypatch.setattr(app, "CACHE", tmp_path / "cache")
    model = HeightModel(build("unet", width=8).eval(), 0.5, "unet", {"width": 8})
    running = app.make_server(model, tmp_path / "jobs", port=0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running
    running.shutdown()
    running.server_close()


def ask(server, method, path, body=None, headers=None):
    link = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    link.request(method, path, body, headers or {})
    answer = link.getresponse()
    data = answer.read()
    link.close()
    return answer.status, data, answer.headers


def new_job(server, files, **settings):
    status, data, _ = ask(server, "POST", "/jobs", json.dumps(settings))
    assert status == 200, data
    job = json.loads(data)["id"]
    for kind, path in files.items():
        status, data, _ = ask(server, "PUT", f"/jobs/{job}/{kind}", path.read_bytes(),
                              {"X-Name": path.name})
        assert status == 200, data
    assert ask(server, "POST", f"/jobs/{job}/start")[0] == 200
    return job, finished(server, job)


def finished(server, job):
    for _ in range(600):
        state = json.loads(ask(server, "GET", f"/jobs/{job}")[1])
        if state["state"] in ("done", "failed", "cancelled"):
            return state
        time.sleep(0.1)
    raise AssertionError(state)


@pytest.fixture
def photo(tmp_path):
    return write_tiff(tmp_path / "town.tif", picture(120, 160).transpose(2, 0, 1))


@pytest.fixture
def hill(tmp_path):
    return write_tiff(tmp_path / "dem.tif", np.full((1, 40, 40), 512, np.float32),
                      transform=rasterio.transform.from_origin(499_500, 2_000_500, 30, 30))


def test_photo_elevation_and_reference_give_files_a_view_and_scores(server, photo, hill, tmp_path):
    job, state = new_job(server, {"photo": photo, "dem": hill, "reference": hill})
    assert state["state"] == "done" and state["kind"] == "absolute", state
    assert state["scores"]["RMSE"] is not None and state["baseline"]["RMSE"] is not None
    status, data, headers = ask(server, "GET", f"/jobs/{job}/{WITH_BUILDINGS}")
    assert status == 200 and "attachment" in headers["Content-Disposition"]
    (tmp_path / "got.tif").write_bytes(data)
    with rasterio.open(tmp_path / "got.tif") as file:
        assert abs(file.read(1).mean() - 512) < 1
    assert ask(server, "GET", f"/jobs/{job}/view.html")[0] == 200


def test_the_3d_view_may_load_its_own_parts_and_nothing_else(server, photo):
    job, _ = new_job(server, {"photo": photo})
    _, page, headers = ask(server, "GET", f"/jobs/{job}/view.html")
    assert b"url(data:font/" in page and b'src="data:image/' in page
    rules = dict(rule.split(maxsplit=1) for rule in
                 headers["Content-Security-Policy"].split("; "))
    assert rules == {"default-src": "'none'", "script-src": "'unsafe-inline'",
                     "style-src": "'unsafe-inline'", "img-src": "data:", "font-src": "data:"}


def test_mistakes_reach_the_page_as_one_sentence(server, tmp_path):
    (tmp_path / "bad.png").write_bytes(b"this is not a picture")
    _, state = new_job(server, {"photo": tmp_path / "bad.png"})
    assert state["state"] == "failed" and "not a picture" in state["error"]
    assert "Traceback" not in state["error"] and str(tmp_path) not in state["error"]


def test_an_unknown_scale_can_be_given(server, tmp_path):
    from PIL import Image
    Image.fromarray(picture(120, 160)).save(tmp_path / "a.png")
    assert new_job(server, {"photo": tmp_path / "a.png"})[1]["kind"] == "relative"
    _, state = new_job(server, {"photo": tmp_path / "a.png"}, metres_per_pixel=0.6)
    assert state["kind"] == "above ground"


def test_the_page_is_served_with_strict_rules(server):
    status, data, headers = ask(server, "GET", "/")
    assert status == 200 and b"<html" in data
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert b"http://" not in data and b"https://" not in data.replace(b"https://github.com", b"")


@pytest.mark.parametrize("path", [
    "/../src/app.py", "/jobs/../../README.md", "/jobs/nothing", "/jobs/nothing/view.html",
    "/%2e%2e/README.md", "/jobs/"])
def test_paths_cannot_leave_the_job_folder(server, path):
    assert ask(server, "GET", path)[0] == 404


def test_other_websites_cannot_use_the_app(server):
    """A page on the internet can send requests to this address, but not with these headers."""
    port = server.server_port
    assert ask(server, "GET", "/", headers={"Host": "evil.example"})[0] == 403
    assert ask(server, "POST", "/jobs", "{}", {"Origin": "http://evil.example"})[0] == 403
    assert ask(server, "POST", "/jobs", "{}", {"Origin": f"http://localhost:{port}"})[0] == 200


def test_too_large_uploads_are_refused_before_reading(server):
    job = json.loads(ask(server, "POST", "/jobs", "{}")[1])["id"]
    status, data, _ = ask(server, "PUT", f"/jobs/{job}/photo", b"",
                          {"Content-Length": str(10**12), "X-Name": "a.tif"})
    assert status == 413 and b"large" in data


def test_a_job_without_a_photo_is_refused(server):
    job = json.loads(ask(server, "POST", "/jobs", "{}")[1])["id"]
    assert ask(server, "POST", f"/jobs/{job}/start")[0] == 400


def test_an_unexpected_error_does_not_stop_the_app(server, photo, monkeypatch):
    def broken(*args, **more):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(app, "estimate", broken)
    _, state = new_job(server, {"photo": photo})
    assert state["state"] == "failed" and "secret detail" not in state["error"]
    monkeypatch.undo()
    assert new_job(server, {"photo": photo})[1]["state"] == "done"


def test_the_page_can_follow_a_large_photo(server, photo, hill, monkeypatch):
    seen = []
    whole = HeightModel.look

    def followed(self, image, pixel, tell, **more):
        def note(share):
            tell(share)
            seen.extend(job.get("share") for job in server.RequestHandlerClass.jobs.all.values())
        return whole(self, image, pixel, tell=note, **more)

    monkeypatch.setattr(HeightModel, "look", followed)
    _, state = new_job(server, {"photo": photo, "dem": hill})
    assert state["state"] == "done" and seen[-1] == 1 and "share" not in state


def test_a_photo_can_be_cancelled_and_so_can_one_that_waits(server, photo, hill, monkeypatch):
    jobs = server.RequestHandlerClass.jobs
    begun, go_on, windows = threading.Event(), threading.Event(), []

    def slow(self, image, pixel, tell, **more):
        for window in range(3):
            windows.append(window)
            begun.set()
            assert go_on.wait(20)
            tell((window + 1) / 3)

    monkeypatch.setattr(HeightModel, "look", slow)
    names = []
    for _ in range(2):  # the second one waits for the first
        name = json.loads(ask(server, "POST", "/jobs", "{}")[1])["id"]
        for kind, path in {"photo": photo, "dem": hill}.items():
            ask(server, "PUT", f"/jobs/{name}/{kind}", path.read_bytes(), {"X-Name": path.name})
        ask(server, "POST", f"/jobs/{name}/start")
        assert begun.wait(20)
        names.append(name)
    for name in reversed(names):
        assert ask(server, "POST", f"/jobs/{name}/cancel")[0] == 200
    go_on.set()
    for name in names:
        assert finished(server, name)["state"] == "cancelled"
    assert windows == [0], "it stops after the window it is in"
    monkeypatch.undo()
    assert new_job(server, {"photo": photo})[1]["state"] == "done"
    assert not any((jobs.folder / name).exists() for name in names), "the uploads are deleted"


def test_cancelling_late_or_twice_changes_nothing(server, photo):
    name, state = new_job(server, {"photo": photo})
    assert state["state"] == "done"
    assert ask(server, "POST", f"/jobs/{name}/cancel")[0] == 200
    assert ask(server, "GET", f"/jobs/{name}/view.html")[0] == 200
    assert ask(server, "POST", "/jobs/unknown/cancel")[0] == 404


def test_the_bundled_samples_are_listed_and_run_without_internet(server):
    samples = json.loads(ask(server, "GET", "/samples")[1])["samples"]
    assert [s["name"] for s in samples] == ["imphal", "town", "hillside", "valley", "picture"]
    assert all(s["title"] and s["text"] for s in samples)
    status, data, headers = ask(server, "GET", "/samples/town/small.jpg")
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and data[:2] == b"\xff\xd8"
    kinds = {}
    for name in ("imphal", "valley", "picture"):
        status, data, _ = ask(server, "POST", f"/samples/{name}/start")
        assert status == 200
        job = json.loads(data)["id"]
        kinds[name] = finished(server, job)
        title = next(s["title"] for s in samples if s["name"] == name)
        assert title.encode() in ask(server, "GET", f"/jobs/{job}/view.html")[1]
    assert kinds["valley"]["kind"] == "absolute" and kinds["valley"]["scores"]["RMSE"] > 0
    assert kinds["imphal"]["kind"] == "absolute"
    assert kinds["imphal"]["scores"] is None  # nobody measured there with a laser
    assert kinds["picture"]["kind"] == "relative" and kinds["picture"]["scores"] is None
    assert "relative_height.tif" in kinds["picture"]["results"]


@pytest.mark.parametrize("path", ["/samples/nothing/small.jpg", "/samples/../small.jpg",
                                  "/samples/town/photo.tif", "/samples/town/../../README.md"])
def test_only_the_previews_of_samples_are_served(server, path):
    assert ask(server, "GET", path)[0] == 404


def test_both_versions_of_the_surface_can_be_downloaded(server, photo, hill):
    job, state = new_job(server, {"photo": photo, "dem": hill})
    for name in (WITH_BUILDINGS, LARGE_SHAPES):
        assert name in state["results"] and ask(server, "GET", f"/jobs/{job}/{name}")[0] == 200


def test_zero_levels_chosen_in_the_page_are_used(server, photo, hill, tmp_path):
    job, state = new_job(server, {"photo": photo, "dem": hill}, dem_datum="wgs84", datum="egm2008")
    assert "EGM2008" in state["datum"]
    (tmp_path / "got.tif").write_bytes(ask(server, "GET", f"/jobs/{job}/{WITH_BUILDINGS}")[1])
    with rasterio.open(tmp_path / "got.tif") as file:
        assert file.read(1).mean() > 512 + 30  # here the ellipsoid lies well above the sea


def test_colour_bands_can_be_stated_in_the_page(server, photo):
    _, state = new_job(server, {"photo": photo}, bands=[3, 2, 9])
    assert state["state"] == "failed" and "band" in state["error"]
    assert ask(server, "POST", "/jobs", json.dumps({"bands": ["1", 2, 3]}))[0] == 400
    assert ask(server, "POST", "/jobs", json.dumps({"bands": "321"}))[0] == 400


def test_every_sample_is_named_with_its_source():
    """Free photos may be passed on only when the source is named."""
    text = (app.SAMPLES / "README.md").read_text("utf-8")
    assert all(f"`{name}`" in text for name in app.samples())
    assert "OpenAerialMap" in text and "creativecommons.org/licenses/by/4.0" in text


def test_the_samples_are_part_of_the_repository():
    """Data files are ignored by Git, and once the samples were too."""
    listed = subprocess.run(["git", "ls-files", "examples"], cwd=app.SAMPLES.parent, text=True,
                            capture_output=True, check=False)
    if listed.returncode:
        pytest.skip("not a Git clone")
    for folder in app.samples().values():
        for path in folder.iterdir():
            assert f"examples/{folder.name}/{path.name}" in listed.stdout.split()


def test_an_upload_that_breaks_off_leaves_nothing_behind(server, tmp_path):
    job = json.loads(ask(server, "POST", "/jobs", "{}")[1])["id"]
    with socket.create_connection(("127.0.0.1", server.server_port)) as link:
        link.sendall(f"PUT /jobs/{job}/photo HTTP/1.1\r\nHost: 127.0.0.1:{server.server_port}\r\n"
                     "X-Name: a.png\r\nContent-Length: 5000\r\n\r\nonly a little".encode())
        link.shutdown(socket.SHUT_WR)
        while link.recv(4096):  # until the server has finished with it
            pass
    assert not [p for p in (tmp_path / "jobs" / job).rglob("*") if p.is_file()]
    status, data, _ = ask(server, "POST", f"/jobs/{job}/start")
    assert status == 400 and b"choose a photo" in data


def test_folders_of_a_program_that_was_killed_are_cleaned_up(tmp_path):
    for name, owner in (("depthwizard-dead", 2**22 + 1), ("depthwizard-alive", os.getpid())):
        (tmp_path / name).mkdir()
        (tmp_path / name / "owner").write_text(str(owner))
    (tmp_path / "depthwizard-other").mkdir()  # not ours: no owner is written in it
    app.clean_up(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["depthwizard-alive", "depthwizard-other"]


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such signals")
@pytest.mark.parametrize("sign", ["SIGTERM", "SIGHUP"])
def test_closing_the_window_deletes_the_uploads(tmp_path, sign):
    model = tmp_path / "m.safetensors"
    HeightModel(build("unet", width=8), 0.5, "unet", {"width": 8}).save(model)
    running = subprocess.Popen(
        [sys.executable, "-m", "scripts.app", "--no-browser", "--port", "0", "--device", "cpu",
         "--model", str(model)], cwd=app.SAMPLES.parent, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "TMPDIR": str(tmp_path)})
    assert "running at" in running.stdout.readline()
    assert list(tmp_path.glob("depthwizard-*"))
    running.send_signal(getattr(signal, sign))
    running.wait(20)
    assert not list(tmp_path.glob("depthwizard-*"))
