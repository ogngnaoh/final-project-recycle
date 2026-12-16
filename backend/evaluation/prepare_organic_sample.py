"""Reproduce frozen public organic samples without running a classifier.

Run from backend with ``python -m evaluation.prepare_organic_sample``. Network
access occurs only during this explicit command; existing files are verified.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
SOURCE_PREFIXES = (
    "https://raw.githubusercontent.com/sam-single/realwaste/"
    "156e8e9154eeb163df30fcfd767f55b19633bb06/",
    "https://raw.githubusercontent.com/fruits-360/fruits-360-original-size/"
    "d08d3d5b1abfdace697870b0f6aeee0a4edb74b4/",
)


def _destination(row, directory):
    """Restrict writes to the manifest's dedicated ignored image directory."""
    image = row.get("image")
    if not isinstance(image, str):
        raise ValueError("image must be a relative path")
    relative = Path(image)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("image must not be absolute or traverse parents")
    expected_root = directory / "local" / "organic-holdout"
    if expected_root.resolve() != expected_root:
        raise ValueError("image root must not be a symlink")
    destination = (directory / relative).resolve()
    if not destination.is_relative_to(expected_root):
        raise ValueError("image must be under local/organic-holdout")
    return destination


def _validate_row(row, directory):
    """Validate source identity and destination before any network request."""
    if not isinstance(row, dict):
        raise ValueError("manifest entries must be objects")
    destination = _destination(row, directory)
    url = row.get("download_url")
    if not isinstance(url, str) or not url.startswith(SOURCE_PREFIXES):
        raise ValueError("download_url must use an approved pinned author source")
    parsed = urlsplit(url)
    if parsed.query or parsed.fragment or "/../" in parsed.path:
        raise ValueError("source URL must not contain a query, fragment or traversal")
    for key, length in (("sha256", 64), ("source_git_blob_sha1", 40)):
        value = row.get(key)
        if (
            not isinstance(value, str)
            or len(value) != length
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError(f"{key} must be a lowercase hexadecimal digest")
    for key in ("source_expected_bytes", "width", "height"):
        value = row.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if row["source_expected_bytes"] > MAX_BYTES:
        raise ValueError("source_expected_bytes exceeds 8 MiB")
    if row["width"] * row["height"] > MAX_PIXELS:
        raise ValueError("manifest dimensions exceed 20 million pixels")
    return destination


def _verify(raw, row):
    """Check original file identity, image dimensions and orientation."""
    if len(raw) > MAX_BYTES or len(raw) != row["source_expected_bytes"]:
        raise ValueError("file size differs from the frozen source")
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("file SHA256 differs from the frozen sample")
    git_blob = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
    if hashlib.sha1(git_blob).hexdigest() != row["source_git_blob_sha1"]:
        raise ValueError("Git blob SHA1 differs from the pinned author source")
    with Image.open(io.BytesIO(raw)) as picture:
        if picture.size != (row["width"], row["height"]):
            raise ValueError("image dimensions differ from the frozen sample")
        if picture.getexif().get(274, 1) != 1:
            raise ValueError("image has an unexpected EXIF orientation")
        picture.load()


def _prepare(row, destination):
    """Verify an existing file, or atomically install verified original bytes."""
    if destination.exists():
        with destination.open("rb") as source:
            _verify(source.read(MAX_BYTES + 1), row)
        return "verified"
    url = row["download_url"]
    request = Request(url, headers={"User-Agent": "EcoSort-public-sample/1.0"})
    with urlopen(request, timeout=45) as response:
        if response.url != url:
            raise ValueError("unexpected source redirect")
        raw = response.read(MAX_BYTES + 1)
    _verify(raw, row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".organic-", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        # Linking fails if another file appeared, so no existing data is replaced.
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return "downloaded"


def prepare_manifest(manifest):
    """Prepare all records, reporting every failure and never replacing a file."""
    manifest = Path(manifest).resolve()
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest must be a nonempty list")
    destinations = [_validate_row(row, manifest.parent) for row in rows]
    if len(set(destinations)) != len(destinations):
        raise ValueError("duplicate image destinations in manifest")
    failures = 0
    for row, destination in zip(rows, destinations):
        try:
            status = _prepare(row, destination)
            print(f"{status}: {row['image']}")
        except (OSError, ValueError) as error:
            failures += 1
            print(f"FAILED {row['image']}: {error}", file=sys.stderr)
    return failures


def main():
    """Download only the final frozen manifest's public files on explicit use."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("organic-holdout-manifest.json"),
    )
    arguments = parser.parse_args()
    try:
        return 1 if prepare_manifest(arguments.manifest) else 0
    except (OSError, ValueError) as error:
        print(f"Cannot prepare sample: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
