"""Recreate the pinned public sample crops; network access occurs only on request.

Run from backend: ``python -m evaluation.prepare_item_sample``. Images remain in
the ignored evaluation/local directory. Existing files are never overwritten.
"""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen

from PIL import Image, UnidentifiedImageError

ALLOWED_URL_PREFIX = (
    "https://huggingface.co/datasets/pictograph/taco/resolve/"
    "bfac5b10c53ae66922a252bd00a4eacb95a43591/"
)
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_SOURCE_PIXELS = 40_000_000
DEFAULT_MANIFEST = Path(__file__).with_name("item-sample-manifest.json")
REQUIRED_FIELDS = {
    "image",
    "download_url",
    "crop_box",
    "source_width",
    "source_height",
    "sha256",
}


@dataclass(frozen=True)
class Crop:
    """A validated local output and immutable source/crop description."""

    destination: Path
    url: str
    box: tuple
    size: tuple
    sha256: str


def _destination(directory, image):
    if not isinstance(image, str) or not image:
        raise ValueError("image must be a relative path beneath local/.")
    relative = Path(image)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) < 2
        or relative.parts[0] != "local"
        or relative.suffix.lower() not in {".jpg", ".jpeg"}
    ):
        raise ValueError("image must be a JPEG path beneath local/ without traversal.")
    destination = directory / relative
    for component in (destination, *destination.parents):
        if component == directory:
            break
        if component.is_symlink():
            raise ValueError(f"Refusing symbolic link in output path: {component}")
    if not destination.resolve().is_relative_to(directory / "local"):
        raise ValueError("Image destination escapes the local/ directory.")
    return destination


def _validate_crop(row, directory):
    if not isinstance(row, dict) or not REQUIRED_FIELDS.issubset(row):
        raise ValueError(f"Each row must include {', '.join(sorted(REQUIRED_FIELDS))}.")
    destination = _destination(directory, row["image"])
    url = row["download_url"]
    if not isinstance(url, str) or not re.fullmatch(
        re.escape(ALLOWED_URL_PREFIX) + r"train/[A-Za-z0-9_-]+\.(?:jpg|JPG|jpeg|JPEG)",
        url,
    ):
        raise ValueError("download_url must use the pinned Hugging Face TACO source.")
    size = (row["source_width"], row["source_height"])
    if (
        any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in size
        )
        or size[0] * size[1] > MAX_SOURCE_PIXELS
    ):
        raise ValueError("Source dimensions must be positive integers within 40 MP.")
    box = row["crop_box"]
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(not isinstance(value, int) or isinstance(value, bool) for value in box)
        or not 0 <= box[0] < box[2] <= size[0]
        or not 0 <= box[1] < box[3] <= size[1]
    ):
        raise ValueError("crop_box must contain four integer bounds within the source.")
    checksum = row["sha256"]
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("sha256 must contain 64 lowercase hexadecimal characters.")
    return Crop(destination, url, tuple(box), size, checksum)


def load_crops(manifest):
    """Validate the complete manifest before downloading or creating files."""
    manifest = Path(manifest).resolve()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Manifest must be a non-empty JSON list.")
    crops = []
    destinations = set()
    for number, row in enumerate(data, start=1):
        try:
            crop = _validate_crop(row, manifest.parent)
        except ValueError as exc:
            raise ValueError(f"Manifest row {number}: {exc}") from exc
        if crop.destination in destinations:
            raise ValueError(f"Manifest row {number}: duplicate destination.")
        destinations.add(crop.destination)
        crops.append(crop)
    return crops


def _reuse_verified(crop):
    if not crop.destination.exists():
        return False
    if not crop.destination.is_file() or crop.destination.is_symlink():
        raise ValueError(f"Refusing non-file destination: {crop.destination}")
    with crop.destination.open("rb") as existing:
        contents = existing.read(MAX_DOWNLOAD_BYTES + 1)
    if (
        len(contents) > MAX_DOWNLOAD_BYTES
        or hashlib.sha256(contents).hexdigest() != crop.sha256
    ):
        raise ValueError(
            f"Existing crop checksum mismatch; preserved without overwriting: "
            f"{crop.destination}"
        )
    return True


def _download_crop(crop):
    with urlopen(crop.url, timeout=30) as response:
        raw = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(raw) > MAX_DOWNLOAD_BYTES:
        raise ValueError("Source download exceeds 64 MiB.")
    try:
        with Image.open(BytesIO(raw)) as source:
            if source.size != crop.size:
                raise ValueError(
                    f"Source dimensions {source.size} do not match {crop.size}."
                )
            source.load()
            output = BytesIO()
            source.convert("RGB").crop(crop.box).save(output, "JPEG", quality=95)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot decode source image: {exc}") from exc
    contents = output.getvalue()
    if hashlib.sha256(contents).hexdigest() != crop.sha256:
        raise ValueError(
            "Recreated crop checksum mismatch; no file installed. "
            "Use the project's pinned Pillow version and unchanged manifest."
        )
    return contents


def prepare_crop(crop):
    """Reuse a verified crop or download, verify, and install without replacing data."""
    if _reuse_verified(crop):
        return "reused"
    contents = _download_crop(crop)
    crop.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".crop-",
            suffix=".part",
            dir=crop.destination.parent,
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
        # A hard link publishes the complete file atomically and refuses any
        # existing destination, including a file created while we downloaded.
        os.link(temporary, crop.destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return "downloaded"


def main(argv=None):
    """Explicitly prepare every pinned photo, stopping on any integrity failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    try:
        counts = {"reused": 0, "downloaded": 0}
        for crop in load_crops(args.manifest):
            counts[prepare_crop(crop)] += 1
    except (OSError, ValueError, UnicodeError) as exc:
        parser.exit(1, f"Sample preparation error: {exc}\n")
    print(
        f"Prepared sample: {counts['downloaded']} downloaded, {counts['reused']} reused."
    )


if __name__ == "__main__":
    main()
