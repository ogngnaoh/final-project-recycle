"""Explicit optional model installation: python -m ml.download_items."""

# Keep this optional install path independent of the existing model downloader.
# Their small atomic-install sequences deliberately have the same safety checks.
# pylint: disable=duplicate-code

import argparse
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

from .item_catalog import DEFAULT_ITEM_MODEL_PATH, ITEM_MODEL_BYTES, ITEM_MODEL_URL
from .item_model import verify_item_model


def download_item_model(destination: Path) -> Path:
    """Verify a pinned image encoder before atomically installing it."""
    destination = Path(destination)
    if destination.exists():
        verify_item_model(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".part", delete=False
        ) as output:
            temporary = Path(output.name)
            with urlopen(ITEM_MODEL_URL, timeout=60) as response:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > ITEM_MODEL_BYTES:
                        raise ValueError("Item model exceeds expected size.")
                    output.write(chunk)
        verify_item_model(temporary)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    """Download during setup only; classification never accesses the network."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.getenv("ML_ITEM_MODEL_PATH") or DEFAULT_ITEM_MODEL_PATH),
    )
    args = parser.parse_args()
    print(f"Verified item model: {download_item_model(args.output)}")


if __name__ == "__main__":
    main()
