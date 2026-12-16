"""Classify a local image: python -m ml path/to/item.jpg."""

import argparse
import json
from pathlib import Path

from .classifier import ImageClassifier
from .errors import (
    InvalidImageError,
    ImageTooLargeError,
    UnsupportedImageError,
    ModelUnavailableError,
)
from .preprocessing import MAX_IMAGE_BYTES


def main():
    """Print one result as JSON, or a readable CLI error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        with args.image.open("rb") as image:
            result = ImageClassifier().classify(image.read(MAX_IMAGE_BYTES + 1))
    except (
        OSError,
        InvalidImageError,
        ImageTooLargeError,
        UnsupportedImageError,
        ModelUnavailableError,
    ) as exc:
        parser.exit(1, f"Classification error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
