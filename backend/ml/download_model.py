"""Install both verified classification models: python -m ml.download_model."""

import argparse
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

from .catalog import DEFAULT_MODEL_PATH, MODEL_BYTES, MODEL_URL
from .download_items import download_item_model
from .item_catalog import DEFAULT_ITEM_MODEL_PATH
from .model import verify_model


def download_model(destination: Path) -> Path:
    """Install the pinned artifact atomically; leave existing files on failure."""
    destination = Path(destination)
    if destination.exists():
        verify_model(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".part", delete=False
        ) as output:
            temporary = Path(output.name)
            with urlopen(MODEL_URL, timeout=60) as response:
                total = 0
                while chunk := response.read(64 * 1024):
                    total += len(chunk)
                    if total > MODEL_BYTES:
                        raise ValueError("Downloaded model exceeds expected size.")
                    output.write(chunk)
        verify_model(temporary)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    """Download only when explicitly requested by a developer/deployment step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.getenv("ML_MODEL_PATH") or DEFAULT_MODEL_PATH),
    )
    args = parser.parse_args()
    baseline = download_model(args.output)
    cross_check = download_item_model(
        Path(os.getenv("ML_ITEM_MODEL_PATH") or DEFAULT_ITEM_MODEL_PATH)
    )
    print(f"Verified model: {baseline}")
    print(f"Verified cross-check model: {cross_check}")


if __name__ == "__main__":
    main()
