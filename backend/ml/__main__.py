"""Classify a local image: python -m ml path/to/item.jpg."""

import argparse
import json
import os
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
    parser.add_argument(
        "--require-refinement",
        action="store_true",
        help="Fail if the optional category cross-check is disabled or unavailable.",
    )
    args = parser.parse_args()
    try:
        if args.require_refinement and os.getenv("ML_ITEM_REFINEMENT", "auto") == "off":
            raise ModelUnavailableError(
                "Item refinement is disabled (ML_ITEM_REFINEMENT=off); "
                "enable auto for this check."
            )
        with args.image.open("rb") as image:
            result = ImageClassifier().classify(image.read(MAX_IMAGE_BYTES + 1))
        if args.require_refinement and result.get("decision", {}).get("status") not in {
            "identified",
            "uncertain",
            "fallback",
        }:
            raise ModelUnavailableError(
                "Item refinement is unavailable; run python -m ml.download_items "
                "and check ML_ITEM_MODEL_PATH."
            )
        if (
            args.require_refinement
            and result.get("decision", {}).get("contextual_glass", {}).get("status")
            == "unavailable"
        ):
            raise ModelUnavailableError(
                "Glass context inference is unavailable; verify the bundled "
                "material_context_embeddings.npz and the item model."
            )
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
