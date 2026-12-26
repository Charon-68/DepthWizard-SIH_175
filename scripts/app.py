"""
DepthWizard in your browser: drop a photo, get heights and a 3D view.

    python -m scripts.app

Everything runs on this computer. The page answers to this computer only, and the one thing it
may fetch from the internet is the elevation model around a photo that has coordinates.
"""

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import tempfile
import threading
import traceback
import webbrowser
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import torch

from scripts.predict import CACHE, show_download
from src.datum import DATUMS
from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import LARGE_SHAPES, WITH_BUILDINGS, estimate, find_elevation, save, view
from src.terrain import read_elevation, read_points
from src.weights import find_model

PAGE = Path(__file__).resolve().parents[1] / "src" / "app.html"
SAMPLES = Path(__file__).resolve().parents[1] / "examples"
KINDS = ("photo", "dem", "points", "reference")
RESULTS = {"view.html": "text/html; charset=utf-8",
           WITH_BUILDINGS: "image/tiff", LARGE_SHAPES: "image/tiff",
           "uncertainty.tif": "image/tiff", "height_above_ground.tif": "image/tiff",
           "relative_height.tif": "image/tiff",
           "scene.glb": "model/gltf-binary",
           "buildings.geojson": "application/geo+json",
           "buildings.csv": "text/csv; charset=utf-8",
           "about.json": "application/json"}
MOST_BYTES = 2 * 10**9
KEEP_FREE = 10**9  # bytes left on the disk whatever is uploaded
BLOCK = 1 << 20


def is_running(process: int) -> bool:
    if os.name == "nt":  # there os.kill with 0 is no question: it presses Control-C
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        may_wait, refused, ended = 0x100000, 5, 0
        handle = kernel.OpenProcess(may_wait, False, process)
        if not handle:
            return ctypes.get_last_error() == refused  # it belongs to somebody else
        handle = ctypes.c_void_p(handle)
        answer = kernel.WaitForSingleObject(handle, 0)
        kernel.CloseHandle(handle)
        return answer != ended
    try:
        os.kill(process, 0)  # 0 only asks
    except (ProcessLookupError, OverflowError):
        return False
    except OSError:
        pass  # it belongs to somebody else
    return True


def clean_up(folder: Path) -> None:
    """Delete what a DepthWizard left behind that was killed before it could do so itself."""
    for owner in folder.glob("depthwizard-*/owner"):
        with suppress(OSError, ValueError):  # somebody else's, or half written
            if not is_running(int(owner.read_text("utf-8"))):
                shutil.rmtree(owner.parent, ignore_errors=True)


def samples() -> dict[str, Path]:
    """The photos that come with DepthWizard, by name, in the order of the page."""
    found = {path.parent: json.loads(path.read_text("utf-8"))
             for path in SAMPLES.glob("*/about.json")}
    return {folder.name: folder for folder in
            sorted(found, key=lambda folder: found[folder]["place in the list"])}


class Refused(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code = code


class Cancelled(Exception):
    """The person at the page no longer wants this photo."""


class Jobs:
    """Photos wait in line, because two at once would not fit in a small computer's memory."""

    def __init__(self, model: HeightModel, folder: Path):
        self.model, self.folder = model, folder
        self.all: dict[str, dict] = {}
        self.turn = threading.Lock()

    def new(self, settings: dict) -> str:
        name = secrets.token_hex(8)
        scale = settings.get("metres_per_pixel")
        if scale is not None and not isinstance(scale, int | float):
            raise Refused(400, "the metres per pixel must be a number")
        bands = settings.get("bands")
        if bands and not (isinstance(bands, list) and all(type(band) is int for band in bands)):
            raise Refused(400, "the colour bands must be three whole numbers, such as 3 2 1")
        self.all[name] = {"state": "new", "step": "", "scale": scale, "files": {}, "bands": bands,
                          "elevation": "none" if settings.get("elevation") == "none"
                          else "copernicus",
                          **{key: settings.get(key) if settings.get(key) in DATUMS else None
                             for key in ("datum", "dem_datum", "reference_datum")}}
        (self.folder / name).mkdir(parents=True)
        return name

    def sample(self, folder: Path) -> str:
        about = json.loads((folder / "about.json").read_text("utf-8"))
        name = self.new(about.get("settings", {}))
        self.all[name]["title"] = about["title"]
        for kind in KINDS:
            for path in folder.glob(f"{kind}.*"):
                self.all[name]["files"][kind] = path
        return name

    def start(self, name: str) -> None:
        job = self.all[name]
        if job["state"] != "new":
            raise Refused(409, "this photo was already started")
        if "photo" not in job["files"]:
            raise Refused(400, "choose a photo first")
        job["state"], job["step"] = "waiting", "Waiting for the photo before this one"
        threading.Thread(target=self._run, args=(name,), daemon=True).start()

    def cancel(self, name: str) -> None:
        """It stops at its next step or window. A photo that is done stays."""
        self.all[name]["cancel"] = True

    def _run(self, name: str) -> None:
        job = self.all[name]
        files, folder = job["files"], self.folder / name

        def tell(**news) -> None:
            if job.get("cancel"):
                raise Cancelled
            job.update(news)

        with self.turn:
            try:
                tell(state="working", step="Reading the photo")
                photo = read_photo(files["photo"], job["scale"], bands=job["bands"])
                tell(step="Finding the elevation around the photo")
                source = files.get("dem", job["elevation"])
                elevation = find_elevation(photo, source, CACHE, job["dem_datum"])
                points = files.get("points")
                points = read_points(points, photo) if points and photo.crs else points
                reference = files.get("reference")
                reference = reference and read_elevation(reference, job["reference_datum"],
                                                       photo)
                tell(step="Estimating heights")
                result = estimate(photo, self.model, elevation, points, reference,
                                  datum=job["datum"],
                                  tell=lambda share: tell(share=share))
                job.pop("share", None)
                tell(step="Building the 3D view")
                save(result, folder)
                view(result, folder / "view.html", job.get("title", files["photo"].name))
                job.update(state="done", step="", kind=result.kind, datum=result.datum,
                           scores=result.scores, baseline=result.baseline, notes=result.notes,
                           results=[f for f in RESULTS if (folder / f).exists()])
            except Cancelled:
                shutil.rmtree(folder, ignore_errors=True)
                job.pop("share", None)
                job.update(state="cancelled", step="")
            except ValueError as error:  # every message for people in this project is one
                job.update(state="failed", error=str(error))
            except Exception:
                traceback.print_exc()  # for the terminal, not for the page
                job.update(state="failed", error="Something went wrong inside DepthWizard. The "
                           "terminal window shows the details")

    def about(self, name: str) -> dict:
        return {k: v for k, v in self.all[name].items() if k not in ("files", "scale", "cancel")}


class Handler(BaseHTTPRequestHandler):
    jobs: Jobs
    timeout = 60  # seconds of silence before a connection is dropped

    def log_message(self, *_):
        pass

    def _send(self, code: int, body: bytes, kind="application/json", rules="default-src 'none'",
              **headers) -> None:
        self.send_response(code)
        for name, value in {
            "Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store",
            "Content-Security-Policy": rules, "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer", **headers,
        }.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def _say(self, code: int, **values) -> None:
        self._send(code, json.dumps(values).encode())

    def _check_sender(self) -> None:
        """Refuse other websites, also those that point their own name at this computer."""
        own = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in own or \
                (origin is not None and urlsplit(origin).netloc not in own):
            raise Refused(403, "this page answers to this computer only")

    def _body(self, most: int) -> int:
        try:
            size = int(self.headers.get("Content-Length", 0))
        except ValueError:
            size = -1
        if size < 0:
            raise Refused(400, "the request has no valid length")
        if size > most:
            raise Refused(413, f"the file is too large (more than {most / 1e9:.0f} GB)")
        return size

    def _handle(self, action) -> None:
        try:
            self._check_sender()
            action([part for part in urlsplit(self.path).path.split("/") if part])
        except Refused as refused:
            self.close_connection = True  # a refused upload is not read to its end
            self._say(refused.code, error=str(refused))
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # the page was closed

    def _job(self, parts: list[str]) -> str:
        if len(parts) < 2 or parts[0] != "jobs" or parts[1] not in self.jobs.all:
            raise Refused(404, "there is nothing here")
        return parts[1]

    def _sample(self, parts: list[str]) -> Path:
        if parts[1] not in samples():
            raise Refused(404, "there is nothing here")
        return samples()[parts[1]]

    def _get(self, parts: list[str]) -> None:
        if not parts:
            nonce = secrets.token_urlsafe(16)
            page = PAGE.read_text("utf-8").replace("{{nonce}}", nonce)
            self._send(200, page.encode(), "text/html; charset=utf-8",
                       f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'"
                       "; img-src 'self'; connect-src 'self'; frame-src 'self'")
            return
        if parts == ["samples"]:
            about = {name: (path / "about.json").read_text("utf-8")
                     for name, path in samples().items()}
            self._say(200, samples=[{"name": name, **json.loads(text)}
                                    for name, text in about.items()])
            return
        if len(parts) == 3 and parts[0] == "samples" and parts[2] == "small.jpg":
            self._send(200, (self._sample(parts) / "small.jpg").read_bytes(), "image/jpeg")
            return
        name = self._job(parts)
        if len(parts) == 2:
            self._say(200, **self.jobs.about(name))
            return
        path = self.jobs.folder / name / parts[2]
        if len(parts) > 3 or parts[2] not in RESULTS or not path.exists():
            raise Refused(404, "there is nothing here")
        if parts[2] == "view.html" and "download" not in urlsplit(self.path).query:
            self._send(200, path.read_bytes(), RESULTS[parts[2]],
                       "default-src 'none'; script-src 'unsafe-inline'; style-src "
                       "'unsafe-inline'; img-src data:; font-src data:")
            return
        self._send(200, path.read_bytes(), RESULTS[parts[2]],
                   Content_Disposition=f'attachment; filename="depthwizard_{parts[2]}"')

    def _post(self, parts: list[str]) -> None:
        if parts == ["jobs"]:
            try:
                settings = json.loads(self.rfile.read(self._body(10_000)) or b"{}")
                if not isinstance(settings, dict):
                    raise ValueError
            except ValueError as error:
                raise Refused(400, "the settings cannot be read") from error
            self._say(200, id=self.jobs.new(settings))
        elif len(parts) == 3 and parts[0] == "samples" and parts[2] == "start":
            name = self.jobs.sample(self._sample(parts))
            self.jobs.start(name)
            self._say(200, id=name)
        elif len(parts) == 3 and parts[2] == "start":
            self.jobs.start(self._job(parts))
            self._say(200)
        elif len(parts) == 3 and parts[2] == "cancel":
            self.jobs.cancel(self._job(parts))
            self._say(200)
        else:
            raise Refused(404, "there is nothing here")

    def _put(self, parts: list[str]) -> None:
        job = self.jobs.all[self._job(parts)]
        if len(parts) != 3 or parts[2] not in KINDS:
            raise Refused(404, "there is nothing here")
        if job["state"] != "new":
            raise Refused(409, "this photo was already started")
        size = self._body(MOST_BYTES)
        if shutil.disk_usage(self.jobs.folder).free < size + KEEP_FREE:
            raise Refused(507, "the disk is too full for this file")
        name = re.sub(r"[^\w. ()-]", "_", Path(unquote(self.headers.get("X-Name", ""))).name)
        folder = self.jobs.folder / parts[1] / f"given_{parts[2]}"  # each file has its own folder
        folder.mkdir(exist_ok=True)
        path = folder / (name.lstrip(".")[-100:] or parts[2])
        unfinished = path.with_name(f"{secrets.token_hex(4)}.part")
        try:
            with open(unfinished, "wb") as file:
                while size > 0 and (block := self.rfile.read(min(size, BLOCK))):
                    file.write(block)
                    size -= len(block)
            if size:
                raise Refused(400, "the upload broke off. Try again")
            unfinished.replace(path)
        finally:
            unfinished.unlink(missing_ok=True)
        job["files"][parts[2]] = path
        self._say(200)

    def do_GET(self):
        self._handle(self._get)

    def do_POST(self):
        self._handle(self._post)

    def do_PUT(self):
        self._handle(self._put)


def make_server(model: HeightModel, folder: Path, port: int) -> ThreadingHTTPServer:
    folder.mkdir(parents=True, exist_ok=True)
    handler = type("Handler", (Handler,), {"jobs": Jobs(model, folder)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DepthWizard in your browser.")
    parser.add_argument("--port", type=int, default=8175)
    parser.add_argument("--model", type=Path, help="your own model file")
    parser.add_argument("--no-browser", action="store_true", help="do not open a window")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    for name in ("SIGTERM", "SIGHUP"):  # a closed window ends the program as Control-C does
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)
    if os.name != "nt":  # there, asking whether a program runs would end it
        clean_up(Path(tempfile.gettempdir()))
    with tempfile.TemporaryDirectory(prefix="depthwizard-") as folder:
        (Path(folder) / "owner").write_text(str(os.getpid()))
        try:
            model = HeightModel.load(find_model(args.model, show_download), args.device)
            server = make_server(model, Path(folder), args.port)
        except ValueError as error:
            raise SystemExit(f"{error}") from error
        except OSError as error:
            raise SystemExit(f"Port {args.port} cannot be used ({error.strerror}). "
                             "Choose another with --port") from error
        address = f"http://127.0.0.1:{server.server_port}"
        print(f"DepthWizard is running at {address}\nPress Control-C to stop. Results are "
              "deleted then, so download what you want to keep.", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
