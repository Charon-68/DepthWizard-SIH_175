"""Find the trained model: a file you name, the copy kept here, or the published one."""

import hashlib
import os
import urllib.error
import urllib.request
from pathlib import Path

ADDRESS = ("https://github.com/Charon-68/DepthWizard-SIH_175/releases/download/v2.0/"
           "depthwizard-v2.safetensors")
SHA256 = "59ea64f8819a063d5b70dae56c42d43b2562eabb5f5c3d49533f8eebc2a248a9"
KEPT = Path(__file__).resolve().parents[1] / "models" / "depthwizard-v2.safetensors"
BLOCK = 1 << 20


class WeightsError(ValueError):
    """The model cannot be used. The message is written for the person who wants to run it."""


def checksum(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _download(target: Path, tell) -> None:
    unfinished = target.with_suffix(f".{os.getpid()}.part")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(ADDRESS, timeout=30) as page, open(unfinished, "wb") as file:
            size, done = int(page.headers.get("Content-Length") or 0), 0
            while block := page.read(BLOCK):
                file.write(block)
                done += len(block)
                tell(done, size)
        if checksum(unfinished) != SHA256:
            raise WeightsError("the downloaded model is not the published one (wrong checksum), "
                               "so it was thrown away. Try again")
        unfinished.replace(target)
    except urllib.error.HTTPError as error:
        raise WeightsError(f"the model is not at {ADDRESS} ({error.code}). If you have the file, "
                           f"put it into the folder {KEPT.parent.name}, or name it with "
                           "--model") from error
    except OSError as error:
        raise WeightsError(f"the model could not be downloaded ({error}). Check your internet "
                           "connection. If you have the file, put it into the folder "
                           f"{KEPT.parent.name}, or name it with --model") from error
    finally:
        unfinished.unlink(missing_ok=True)


def find_model(path: Path | None = None, tell=lambda done, size: None) -> Path:
    """`tell` is called with the bytes done and the full size while a download runs."""
    if path is not None:
        if not Path(path).is_file():
            raise WeightsError(f"No such model file: {path}")
        return Path(path)
    if not (KEPT.exists() and checksum(KEPT) == SHA256):
        _download(KEPT, tell)
    return KEPT
