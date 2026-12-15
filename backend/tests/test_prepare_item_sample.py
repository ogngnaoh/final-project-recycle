"""Small offline checks for deterministic sample downloads and safe installation."""

import hashlib
from io import BytesIO
import json
from unittest.mock import Mock

from PIL import Image
import pytest

from evaluation import prepare_item_sample as sample


@pytest.fixture
def photo(tmp_path, monkeypatch):
    source = BytesIO()
    Image.new("RGB", (12, 8), (90, 160, 210)).save(source, "JPEG", quality=90)
    cropped = BytesIO()
    with Image.open(BytesIO(source.getvalue())) as image:
        image.convert("RGB").crop((2, 1, 10, 7)).save(cropped, "JPEG", quality=95)
    row = {
        "image": "local/taco/one.jpg",
        "download_url": sample.ALLOWED_URL_PREFIX + "train/batch_1_000006.jpg",
        "source_width": 12,
        "source_height": 8,
        "crop_box": [2, 1, 10, 7],
        "sha256": hashlib.sha256(cropped.getvalue()).hexdigest(),
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([row]), encoding="utf-8")
    request = Mock(side_effect=lambda *_args, **_kwargs: BytesIO(source.getvalue()))
    monkeypatch.setattr(sample, "urlopen", request)
    return manifest, row, request, source.getvalue(), cropped.getvalue()


def test_download_reproduces_exact_crop_and_reuses_verified_file(photo):
    manifest, _, request, _, expected = photo
    crop = sample.load_crops(manifest)[0]
    assert sample.prepare_crop(crop) == "downloaded"
    assert crop.destination.read_bytes() == expected
    assert sample.prepare_crop(crop) == "reused"
    request.assert_called_once_with(crop.url, timeout=30)
    assert not list(crop.destination.parent.glob("*.part"))


def test_existing_corrupt_file_is_preserved_without_network(photo):
    manifest, _, request, _, _ = photo
    crop = sample.load_crops(manifest)[0]
    crop.destination.parent.mkdir(parents=True)
    crop.destination.write_bytes(b"do not overwrite")
    with pytest.raises(ValueError, match="preserved without overwriting"):
        sample.prepare_crop(crop)
    assert crop.destination.read_bytes() == b"do not overwrite"
    request.assert_not_called()


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"image": "../out.jpg"}, "beneath local"),
        ({"image": "local/../../out.jpg"}, "beneath local"),
        ({"image": "/tmp/out.jpg"}, "beneath local"),
        ({"image": "outside/out.jpg"}, "beneath local"),
        ({"image": "local/result.json"}, "JPEG path"),
        ({"download_url": "https://example.com/source.jpg"}, "pinned Hugging Face"),
        (
            {"download_url": sample.ALLOWED_URL_PREFIX + "../main.jpg"},
            "pinned Hugging Face",
        ),
        (
            {"download_url": sample.ALLOWED_URL_PREFIX + "train/a.jpg?x=1"},
            "pinned Hugging Face",
        ),
        ({"source_width": True}, "dimensions"),
        ({"source_height": 0}, "dimensions"),
        ({"source_height": 9_000_000}, "dimensions"),
        ({"crop_box": [-1, 0, 5, 5]}, "crop_box"),
        ({"crop_box": [0, 0, 20, 5]}, "crop_box"),
        ({"crop_box": [0, 0, 5.0, 5]}, "crop_box"),
        ({"crop_box": [0, 0, 5]}, "crop_box"),
        ({"sha256": "wrong"}, "sha256"),
    ],
)
def test_manifest_rejects_unsafe_or_invalid_metadata_before_network(
    photo, changes, match
):
    manifest, row, request, _, _ = photo
    manifest.write_text(json.dumps([{**row, **changes}]), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        sample.load_crops(manifest)
    request.assert_not_called()


def test_symbolic_link_cannot_redirect_output_outside_local(photo, tmp_path):
    manifest, _, request, _, _ = photo
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "local").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        sample.load_crops(manifest)
    request.assert_not_called()


def test_duplicate_and_missing_metadata_are_rejected(photo):
    manifest, row, _, _, _ = photo
    manifest.write_text(json.dumps([row, row]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate destination"):
        sample.load_crops(manifest)
    manifest.write_text(json.dumps([{"image": "local/a.jpg"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Each row must include"):
        sample.load_crops(manifest)


def test_bounded_download_rejects_excess_before_decoding(photo, monkeypatch):
    manifest, _, request, _, _ = photo
    monkeypatch.setattr(sample, "MAX_DOWNLOAD_BYTES", 4)
    request.side_effect = lambda *_args, **_kwargs: BytesIO(b"123456789")
    crop = sample.load_crops(manifest)[0]
    with pytest.raises(ValueError, match="exceeds 64 MiB"):
        sample.prepare_crop(crop)
    assert not crop.destination.exists()


@pytest.mark.parametrize("kind", ["dimensions", "checksum", "decode"])
def test_download_integrity_errors_do_not_install_any_file(photo, kind):
    manifest, row, request, _, _ = photo
    if kind == "dimensions":
        row["source_width"] = 13
    elif kind == "checksum":
        row["sha256"] = "0" * 64
    else:
        request.side_effect = lambda *_args, **_kwargs: BytesIO(b"not an image")
    manifest.write_text(json.dumps([row]), encoding="utf-8")
    crop = sample.load_crops(manifest)[0]
    with pytest.raises(ValueError, match=kind):
        sample.prepare_crop(crop)
    assert not crop.destination.exists()
    assert not list(manifest.parent.rglob("*.part"))


def test_atomic_install_refuses_racing_file_and_cleans_partial(photo, monkeypatch):
    manifest, _, _, _, _ = photo
    crop = sample.load_crops(manifest)[0]

    def racing_link(_source, destination):
        destination.write_bytes(b"other work")
        raise FileExistsError("destination appeared")

    monkeypatch.setattr(sample.os, "link", racing_link)
    with pytest.raises(FileExistsError, match="appeared"):
        sample.prepare_crop(crop)
    assert crop.destination.read_bytes() == b"other work"
    assert not list(crop.destination.parent.glob("*.part"))


def test_cli_errors_are_actionable_and_success_reports_reuse(photo, capsys):
    manifest, _, request, _, _ = photo
    sample.main(["--manifest", str(manifest)])
    assert "1 downloaded, 0 reused" in capsys.readouterr().out
    sample.main(["--manifest", str(manifest)])
    assert "0 downloaded, 1 reused" in capsys.readouterr().out
    request.assert_called_once()
    manifest.write_text("not json", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        sample.main(["--manifest", str(manifest)])
    assert error.value.code == 1
    assert "Sample preparation error" in capsys.readouterr().err
