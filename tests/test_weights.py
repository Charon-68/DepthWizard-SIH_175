import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src import weights
from src.weights import WeightsError, find_model


@pytest.fixture
def published(tmp_path, monkeypatch):
    """A local web server in the role of the release page."""
    folder = tmp_path / "server"
    folder.mkdir()
    content = b"model" * 50_000
    (folder / "m.safetensors").write_bytes(content)

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=folder))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(weights, "ADDRESS", f"http://127.0.0.1:{server.server_port}/m.safetensors")
    monkeypatch.setattr(weights, "SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(weights, "KEPT", tmp_path / "models" / "m.safetensors")
    yield folder / "m.safetensors"
    server.shutdown()
    server.server_close()


def test_the_checksum_of_the_published_model_is_written_down():
    assert len(bytes.fromhex(weights.SHA256)) == 32


def test_the_model_is_downloaded_once(published):
    path = find_model()
    assert path.read_bytes() == published.read_bytes()
    published.unlink()
    assert find_model() == path  # no second download


def test_a_changed_download_is_refused_and_not_kept(published):
    published.write_bytes(b"something else")
    with pytest.raises(WeightsError, match="not the published one"):
        find_model()
    assert not weights.KEPT.exists() and not list(weights.KEPT.parent.glob("*"))


def test_a_damaged_local_copy_is_replaced(published):
    find_model()
    weights.KEPT.write_bytes(b"half a mod")
    assert find_model().read_bytes() == published.read_bytes()


def test_a_missing_page_or_network_says_what_to_do(published, monkeypatch):
    published.unlink()
    with pytest.raises(WeightsError, match="--model"):
        find_model()
    monkeypatch.setattr(weights, "ADDRESS", "http://127.0.0.1:9/m")
    with pytest.raises(WeightsError, match="internet connection"):
        find_model()


def test_your_own_model_file_is_used_as_it_is(tmp_path):
    mine = tmp_path / "mine.safetensors"
    mine.write_bytes(b"x")
    assert find_model(mine) == mine
    with pytest.raises(WeightsError, match="No such model"):
        find_model(tmp_path / "none.safetensors")
