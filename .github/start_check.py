"""
Starts DepthWizard as a person would, with the start script of this system, and uses it once.

    python .github/start_check.py [model.safetensors]

Without a model it makes a small untrained one: this tests the program, not the heights.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PORT = 8199
PAGE = f"http://127.0.0.1:{PORT}"
WINDOWS = os.name == "nt"
PYTHON = REPO / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
MAKE = """
import sys, torch
from src.height_model import HeightModel
from src.networks import build
torch.manual_seed(0)
options = {"width": 8}
HeightModel(build("unet", **options), 0.5, "unet", options).save(sys.argv[1])
"""


def ask(path: str, body: bytes | None = None, method: str | None = None) -> bytes:
    request = urllib.request.Request(PAGE + path, body, method=method)
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.read()


def wait(what: str, ready, seconds: float, program):
    until = time.time() + seconds
    while time.time() < until:
        if found := ready():
            return found
        if program.poll() is not None:
            sys.exit(f"the start script ended (code {program.returncode}) before: {what}")
        time.sleep(1)
    sys.exit(f"nothing after {seconds:.0f} s: {what}")


def run_job(start, program) -> dict:
    name = json.loads(start())["id"]

    def done():
        job = json.loads(ask(f"/jobs/{name}"))
        return job if job["state"] in ("done", "failed") else None

    job = wait("the result", done, 600, program)
    if job["state"] != "done":
        sys.exit(f"failed: {job}")
    sizes = {file: len(ask(f"/jobs/{name}/{file}?download")) for file in job["results"]}
    print(f"  {job['kind']}, files: {sizes}", flush=True)
    if not sizes or min(sizes.values()) < 100:
        sys.exit("a file is missing or empty")
    return job


def upload() -> bytes:
    """The picture without a place, sent as the page sends it, with a name that is not English."""
    job = json.loads(ask("/jobs", b'{"metres_per_pixel": 0.5}'))["id"]
    request = urllib.request.Request(f"{PAGE}/jobs/{job}/photo", method="PUT",
                                     data=(REPO / "examples/picture/photo.jpg").read_bytes(),
                                     headers={"X-Name": "%E0%A4%AB%E0%A5%8B%E0%A4%9F%E0%A5%8B.jpg"})
    urllib.request.urlopen(request, timeout=60).read()
    ask(f"/jobs/{job}/start", b"")
    return json.dumps({"id": job}).encode()


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        given = sys.argv[1:]
        model = Path(given[0]).resolve() if given else Path(folder) / "small.safetensors"
        script = ["cmd", "/c", "start.bat"] if WINDOWS else ["sh", "start.sh"]
        began = time.time()
        # Sets everything up and prints the help, as the model can only be made after that.
        subprocess.run([*script, "--help"], cwd=REPO, check=True, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL)
        print(f"set up in {time.time() - began:.0f} s", flush=True)
        if not model.exists():
            subprocess.run([PYTHON, "-c", MAKE, model], cwd=REPO, check=True)
        began = time.time()
        program = subprocess.Popen(
            [*script, "--no-browser", "--port", str(PORT), "--device", "cpu", "--model", model],
            cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=not WINDOWS)
        lines = []
        threading.Thread(target=lambda: lines.extend(program.stdout), daemon=True).start()
        try:
            def page():
                try:
                    return ask("/")
                except (urllib.error.URLError, ConnectionError):
                    return None

            text = wait("the page", page, 180, program).decode()
            print(f"page after {time.time() - began:.0f} s", flush=True)
            for sign in {c for c in (REPO / "src/app.html").read_text("utf-8") if ord(c) > 127}:
                if sign not in text:
                    sys.exit(f"the page has lost the sign {sign!a}")
            samples = [s["name"] for s in json.loads(ask("/samples"))["samples"]]
            for name in samples:
                print(name, flush=True)
                run_job(lambda name=name: ask(f"/samples/{name}/start", b""), program)
            print("an upload", flush=True)
            run_job(upload, program)
        finally:
            if WINDOWS:
                subprocess.run(["taskkill", "/t", "/f", "/pid", str(program.pid)], check=False,
                               stdout=subprocess.DEVNULL)
            elif program.poll() is None:
                os.killpg(program.pid, signal.SIGINT)
            try:
                program.wait(30)
            except subprocess.TimeoutExpired:
                sys.exit("the program does not stop")
            finally:
                print("--- what the program said\n" + "".join(lines), flush=True)
        if any("Traceback" in line for line in lines):
            sys.exit("the program reported an error")
    print("START CHECK PASSED")


if __name__ == "__main__":
    main()
