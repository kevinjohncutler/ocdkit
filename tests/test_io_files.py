"""Tests for ocdkit.io: finding image files, their names, and downloads."""
import http.server
import ntpath
import os
import platform
import ssl
import sys
import threading
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from ocdkit.io import adjust_file_path, download_url_to_file, get_image_files, getname

BODY = bytes(range(256)) * 400          # several times the read size, so the loop runs more than once


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        if self.path != "/no-length":
            self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY[:1000] if self.path == "/dropped" else BODY)

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    """Start servers on 127.0.0.1, with HTTPS when a certificate is given; they stop with the test."""
    servers = []

    def start(certificate=None):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        if certificate is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*certificate)
            # the handshake belongs to the request's own thread, so a refused one cannot stop the server
            server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
        server.handle_error = lambda *args: None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http{'' if certificate is None else 's'}://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def private_https(serve, tmp_path_factory):
    """An HTTPS server whose certificate no computer trusts, and the file that would make it trusted."""
    from ocdkit.tls import LocalCA

    folder = tmp_path_factory.mktemp("certificates")
    authority = LocalCA(dir=folder)
    return SimpleNamespace(url=serve(authority.issue_cert(["127.0.0.1"], out_dir=folder)),
                           bundle=str(authority.cert_path))


class TestDownloadUrlToFile:
    @pytest.mark.parametrize("path", ["/file", "/no-length"])
    def test_file_is_complete(self, serve, tmp_path, path):
        dst = tmp_path / "model.bin"
        download_url_to_file(serve() + path, str(dst), progress=False)
        assert dst.read_bytes() == BODY
        assert os.listdir(tmp_path) == ["model.bin"]

    def test_dropped_connection_raises_and_leaves_no_file(self, serve, tmp_path):
        with pytest.raises(OSError, match=f"got 1000 of {len(BODY)} bytes"):
            download_url_to_file(serve() + "/dropped", str(tmp_path / "model.bin"), progress=False)
        assert os.listdir(tmp_path) == []

    def test_dropped_connection_keeps_the_earlier_file(self, serve, tmp_path):
        dst = tmp_path / "model.bin"
        dst.write_bytes(b"earlier")
        with pytest.raises(OSError):
            download_url_to_file(serve() + "/dropped", str(dst), progress=False)
        assert dst.read_bytes() == b"earlier"
        assert os.listdir(tmp_path) == ["model.bin"]

    def test_replaces_the_earlier_file(self, serve, tmp_path):
        dst = tmp_path / "model.bin"
        dst.write_bytes(b"earlier")
        download_url_to_file(serve() + "/file", dst, progress=False)
        assert dst.read_bytes() == BODY

    def test_creates_the_folder(self, serve, tmp_path):
        dst = tmp_path / "models" / "v2" / "model.bin"
        download_url_to_file(serve() + "/file", str(dst), progress=False)
        assert dst.read_bytes() == BODY

    def test_name_without_a_folder(self, serve, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        download_url_to_file(serve() + "/file", "model.bin", progress=False)
        assert (tmp_path / "model.bin").read_bytes() == BODY

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
    def test_permissions_are_those_of_any_new_file(self, serve, tmp_path):
        (tmp_path / "other").touch()
        download_url_to_file(serve() + "/file", str(tmp_path / "model.bin"), progress=False)
        assert (tmp_path / "model.bin").stat().st_mode == (tmp_path / "other").stat().st_mode


class TestDownloadCertificates:
    def test_process_keeps_its_https_checks(self, serve, tmp_path):
        before = ssl._create_default_https_context
        download_url_to_file(serve() + "/file", str(tmp_path / "model.bin"), progress=False)
        assert ssl._create_default_https_context is before
        assert ssl._create_default_https_context().verify_mode == ssl.CERT_REQUIRED

    def test_untrusted_server_is_refused(self, private_https, tmp_path):
        with pytest.raises(URLError, match="CERTIFICATE_VERIFY_FAILED"):
            download_url_to_file(private_https.url + "/file", str(tmp_path / "model.bin"), progress=False)
        assert os.listdir(tmp_path) == []

    @pytest.fixture
    def no_store(self, monkeypatch, tmp_path_factory):
        """A Python without a certificate store: no file, and a folder with nothing in it."""
        empty = str(tmp_path_factory.mktemp("no_store"))
        monkeypatch.setenv("SSL_CERT_FILE", os.path.join(empty, "cert.pem"))
        monkeypatch.setenv("SSL_CERT_DIR", empty)
        monkeypatch.setattr(sys, "platform", "linux")       # Windows keeps its certificates elsewhere

    def test_certifi_replaces_a_missing_store(self, private_https, no_store, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "certifi", SimpleNamespace(where=lambda: private_https.bundle))
        download_url_to_file(private_https.url + "/file", str(tmp_path / "model.bin"), progress=False)
        assert (tmp_path / "model.bin").read_bytes() == BODY

    def test_no_store_and_no_certifi_is_refused(self, private_https, no_store, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "certifi", None)
        with pytest.raises(URLError, match="CERTIFICATE_VERIFY_FAILED"):
            download_url_to_file(private_https.url + "/file", str(tmp_path / "model.bin"), progress=False)

    def test_certifi_does_not_replace_an_existing_store(self, private_https, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "certifi", SimpleNamespace(where=lambda: private_https.bundle))
        monkeypatch.setenv("SSL_CERT_FILE", self._some_other_authority(tmp_path / "other"))
        with pytest.raises(URLError, match="CERTIFICATE_VERIFY_FAILED"):
            download_url_to_file(private_https.url + "/file", str(tmp_path / "model.bin"), progress=False)

    @staticmethod
    def _some_other_authority(folder):
        from ocdkit.tls import LocalCA

        return str(LocalCA(dir=folder).cert_path)


class TestGetImageFiles:
    @staticmethod
    def _touch(folder, *names):
        folder.mkdir(exist_ok=True)
        for name in names:
            (folder / name).touch()
        return folder

    def test_folder_name_with_brackets(self, tmp_path):
        folder = self._touch(tmp_path / "run [1]", "a.png")
        assert get_image_files(str(folder)) == [os.path.join(str(folder), "a.png")]
        assert get_image_files(folder) == get_image_files(str(folder))

    def test_extensions_in_any_case(self, tmp_path):
        self._touch(tmp_path, "a.PNG", "b.TIF", "c.Tiff", "d.jpg", "a_masks.PNG", "notes.TXT")
        names = [os.path.basename(f) for f in get_image_files(tmp_path)]
        assert names == ["a.PNG", "b.TIF", "c.Tiff", "d.jpg"]
        assert get_image_files(tmp_path, extensions=("PNG",)) == [os.path.join(str(tmp_path), "a.PNG")]

    def test_look_one_level_down(self, tmp_path):
        self._touch(tmp_path, "top.tif")
        self._touch(tmp_path / "s [2]", "im10.tif", "im2.TIF")
        self._touch(tmp_path / "s [2]" / "deeper", "no.tif")
        assert get_image_files(tmp_path, look_one_level_down=True) == [
            os.path.join(str(tmp_path), *parts) for parts in (("s [2]", "im2.TIF"), ("s [2]", "im10.tif"), ("top.tif",))]

    def test_relative_folder_stays_relative(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        self._touch(tmp_path / "tr", "im0.tif")
        assert get_image_files("tr") == get_image_files("tr/") == [os.path.join("tr", "im0.tif")]

    def test_hidden_files_stay_out(self, tmp_path):
        """macOS writes a ._ file next to each image on some network drives."""
        self._touch(tmp_path, "a.tif", "._a.tif")
        self._touch(tmp_path / ".trash", "b.tif")
        assert get_image_files(tmp_path, look_one_level_down=True) == [os.path.join(str(tmp_path), "a.tif")]

    def test_extension_with_two_parts(self, tmp_path):
        self._touch(tmp_path, "a.ome.tif", "b.tif")
        assert get_image_files(tmp_path, extensions=("ome.tif",)) == [os.path.join(str(tmp_path), "a.ome.tif")]

    def test_missing_folder(self, tmp_path):
        with pytest.raises(ValueError, match="no images"):
            get_image_files(tmp_path / "missing")


@pytest.mark.parametrize("path, options, name", [
    ("img_01_img_02.tif", dict(prefix="img_"), "01_img_02"),
    ("a_masks_b_masks.png", dict(suffix="_masks"), "a_masks_b"),
    ("img_masks_1.png", dict(suffix="_masks"), "img_masks_1"),
    ("pre_name_suf.tif", dict(prefix="pre_", suffix="_suf"), "name"),
    ("t_7.tif", dict(prefix="t_", padding=3), "007"),
    ("folder/exp.ome.tif", {}, "exp.ome"),
])
def test_getname_strips_only_the_ends(path, options, name):
    assert getname(path, **options) == getname(Path(path), **options) == name


@pytest.mark.parametrize("system, path, adjusted", [
    ("Darwin", "/home/first.last/Data/x", "/Volumes/Data/x"),
    ("Darwin", "/home/first-last/Data/x", "/Volumes/Data/x"),
    ("Darwin", "/home/alice/Data/x", "/Volumes/Data/x"),
    ("Darwin", "/data/home/alice/x", "/data/home/alice/x"),
    ("Linux", "/Volumes/Data/x", "/home/tester/Data/x"),
    ("Linux", "/home/first.last/Data/x", "/home/first.last/Data/x"),
    ("Windows", "/home/first.last/Data/x", r"C:\Users\Tester\Data\x"),
    ("Windows", "/Volumes/Data/x", r"C:\Users\Tester\Data\x"),
])
def test_adjust_file_path(monkeypatch, system, path, adjusted):
    home = {"Windows": r"C:\Users\Tester"}.get(system, "/home/tester")
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(os.path, "expanduser", lambda _: home)
    if system == "Windows":
        monkeypatch.setattr(os.path, "normpath", ntpath.normpath)
    path_type = PureWindowsPath if system == "Windows" else PurePosixPath
    assert adjust_file_path(path) == adjust_file_path(path_type(path)) == adjusted
