"""Offline integrity and installation checks for frozen public organic samples."""

import hashlib
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from PIL import Image
import pytest

from evaluation import prepare_organic_sample as sample


def _response(raw, url):
    """Expose a bounded in-memory response, never an external connection."""
    response = MagicMock()
    response.url = url
    response.read.side_effect = BytesIO(raw).read
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


@pytest.fixture(name="photo")
def organic_photo(tmp_path, monkeypatch):
    """Provide a tiny real JPEG, a frozen manifest and mocked network access."""
    buffer = BytesIO()
    Image.new("RGB", (4, 3), (10, 20, 30)).save(buffer, "JPEG")
    raw = buffer.getvalue()
    row = {
        "image": "local/organic-holdout/one.jpg",
        "download_url": sample.SOURCE_PREFIXES[0] + "fixture.jpg",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source_git_blob_sha1": hashlib.sha1(
            b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
        ).hexdigest(),
        "source_expected_bytes": len(raw),
        "width": 4,
        "height": 3,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([row]), encoding="utf-8")
    response = _response(raw, row["download_url"])
    request = Mock(return_value=response)
    monkeypatch.setattr(sample, "urlopen", request)
    return SimpleNamespace(
        manifest=manifest,
        row=row,
        raw=raw,
        destination=tmp_path / row["image"],
        response=response,
        request=request,
    )


def test_download_installs_verified_bytes_atomically_and_reuses(photo, monkeypatch):
    """Installation sees complete bytes, and subsequent verification is offline."""
    original_link = sample.os.link
    installations = []

    def checked_link(temporary, destination):
        assert not destination.exists()
        assert temporary.read_bytes() == photo.raw
        installations.append(destination)
        original_link(temporary, destination)

    monkeypatch.setattr(sample.os, "link", checked_link)
    assert sample.prepare_manifest(photo.manifest) == 0
    assert photo.destination.read_bytes() == photo.raw
    assert installations == [photo.destination]
    assert not list(photo.destination.parent.glob(".organic-*"))
    photo.response.read.assert_called_once_with(sample.MAX_BYTES + 1)
    (request,) = photo.request.call_args.args
    assert request.full_url == photo.row["download_url"]
    assert photo.request.call_args.kwargs == {"timeout": 45}
    assert sample.prepare_manifest(photo.manifest) == 0
    photo.request.assert_called_once()


def test_existing_corruption_is_preserved_without_download(photo, capsys):
    """A corrupt existing image is an explicit failure, never overwritten."""
    photo.destination.parent.mkdir(parents=True)
    photo.destination.write_bytes(b"preserve existing work")
    assert sample.prepare_manifest(photo.manifest) == 1
    assert photo.destination.read_bytes() == b"preserve existing work"
    photo.request.assert_not_called()
    assert "FAILED" in capsys.readouterr().err


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"image": "../outside.jpg"}, "traverse"),
        ({"image": "local/organic-holdout/../outside.jpg"}, "traverse"),
        ({"image": "/tmp/outside.jpg"}, "absolute"),
        ({"image": "local/other/image.jpg"}, "under local/organic-holdout"),
        ({"image": None}, "relative path"),
        ({"download_url": "https://example.com/image.jpg"}, "pinned author"),
        ({"download_url": sample.SOURCE_PREFIXES[0] + "../x.jpg"}, "traversal"),
        ({"download_url": sample.SOURCE_PREFIXES[0] + "x.jpg?x=1"}, "query"),
        ({"download_url": sample.SOURCE_PREFIXES[0] + "x.jpg#x"}, "fragment"),
        ({"source_expected_bytes": True}, "positive integer"),
        ({"source_expected_bytes": sample.MAX_BYTES + 1}, "8 MiB"),
        ({"width": 0}, "positive integer"),
        ({"height": sample.MAX_PIXELS}, "20 million pixels"),
        ({"sha256": "invalid"}, "hexadecimal"),
        ({"source_git_blob_sha1": "Z" * 40}, "hexadecimal"),
    ],
)
def test_invalid_metadata_is_rejected_before_network(photo, changes, match):
    """Invalid source identity or destinations cannot initiate a download."""
    photo.manifest.write_text(json.dumps([{**photo.row, **changes}]), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        sample.prepare_manifest(photo.manifest)
    photo.request.assert_not_called()


def test_symlink_cannot_redirect_output(photo, tmp_path):
    """A symlinked output root is rejected before writing elsewhere."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "local").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        sample.prepare_manifest(photo.manifest)
    photo.request.assert_not_called()
    assert not list(elsewhere.iterdir())


def test_duplicate_destinations_are_rejected_before_network(photo):
    """Different manifest records cannot overwrite the same destination."""
    photo.manifest.write_text(json.dumps([photo.row, photo.row]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate image destinations"):
        sample.prepare_manifest(photo.manifest)
    photo.request.assert_not_called()


@pytest.mark.parametrize("contents", ["not json", "[]", "{}", "null", "[null]"])
def test_malformed_manifest_is_rejected_before_network(photo, contents):
    """Malformed JSON and malformed record collections fail explicitly."""
    photo.manifest.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        sample.prepare_manifest(photo.manifest)
    photo.request.assert_not_called()


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"source_expected_bytes": 1}, "file size"),
        ({"sha256": "0" * 64}, "file SHA256"),
        ({"source_git_blob_sha1": "0" * 40}, "Git blob SHA1"),
        ({"width": 5}, "dimensions"),
    ],
)
def test_source_integrity_failure_never_installs_file(photo, capsys, changes, match):
    """A valid-looking manifest still requires matching downloaded bytes."""
    photo.manifest.write_text(json.dumps([{**photo.row, **changes}]), encoding="utf-8")
    assert sample.prepare_manifest(photo.manifest) == 1
    assert match in capsys.readouterr().err
    assert not photo.destination.exists()
    assert not list(photo.manifest.parent.rglob(".organic-*"))


def test_oversized_response_is_bounded_and_never_installed(photo, monkeypatch):
    """The downloader reads at most limit plus one byte before rejecting."""
    monkeypatch.setattr(sample, "MAX_BYTES", len(photo.raw))
    response = _response(photo.raw + b"extra bytes", photo.row["download_url"])
    photo.request.return_value = response
    assert sample.prepare_manifest(photo.manifest) == 1
    response.read.assert_called_once_with(len(photo.raw) + 1)
    assert not photo.destination.exists()


def test_redirected_source_is_rejected_before_reading(photo, capsys):
    """A response from a different source cannot supply the frozen image."""
    photo.response.url = "https://example.com/redirected.jpg"
    assert sample.prepare_manifest(photo.manifest) == 1
    assert "unexpected source redirect" in capsys.readouterr().err
    photo.response.read.assert_not_called()
    assert not photo.destination.exists()


def test_racing_destination_is_preserved_and_temporary_file_removed(photo, monkeypatch):
    """An intervening writer wins; the atomic installer never replaces it."""

    def racing_link(_temporary, destination):
        destination.write_bytes(b"other work")
        raise FileExistsError("destination appeared during download")

    monkeypatch.setattr(sample.os, "link", racing_link)
    assert sample.prepare_manifest(photo.manifest) == 1
    assert photo.destination.read_bytes() == b"other work"
    assert not list(photo.destination.parent.glob(".organic-*"))


def test_all_download_failures_are_counted_and_reported(photo, capsys):
    """Multiple failures are retained instead of silently dropping records."""
    second = {**photo.row, "image": "local/organic-holdout/two.jpg"}
    photo.manifest.write_text(json.dumps([photo.row, second]), encoding="utf-8")
    photo.request.side_effect = OSError("offline fixture failure")
    assert sample.prepare_manifest(photo.manifest) == 2
    assert capsys.readouterr().err.count("offline fixture failure") == 2
    assert photo.request.call_count == 2


def test_cli_returns_failure_for_bad_manifest(photo, monkeypatch, capsys):
    """The explicit CLI gives an actionable error and nonzero status."""
    photo.manifest.write_text("not json", encoding="utf-8")
    monkeypatch.setattr(
        sample.sys, "argv", ["prepare", "--manifest", str(photo.manifest)]
    )
    assert sample.main() == 1
    assert "Cannot prepare sample" in capsys.readouterr().err
    photo.request.assert_not_called()
