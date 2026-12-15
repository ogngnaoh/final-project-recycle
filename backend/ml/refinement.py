"""Add a supported object subtype without changing the base material decision."""

import math

import numpy as np

from .errors import ModelUnavailableError
from .item_catalog import ITEM_MODEL_ID, ITEM_MODEL_REVISION, ITEM_TYPES
from .item_model import SiglipPredictor
from .preprocessing import decode_image


class ItemRefiner:  # pylint: disable=too-few-public-methods
    """Conservatively refine an identified broad category using global candidates."""

    def __init__(self, predictor=None, *, min_similarity=0.12, min_margin=0.02):
        if not math.isfinite(min_similarity) or not -1 <= min_similarity <= 1:
            raise ValueError("Minimum similarity must be finite and in [-1, 1].")
        if not math.isfinite(min_margin) or not 0 <= min_margin <= 2:
            raise ValueError("Minimum margin must be finite and in [0, 2].")
        self.predictor = predictor if predictor is not None else SiglipPredictor()
        self.min_similarity = min_similarity
        self.min_margin = min_margin

    def refine(self, image_bytes: bytes, base_result: dict) -> dict:
        """Keep the broad result on abstention, disagreement or unavailable weights."""
        result = dict(base_result)
        result["item_type"] = None
        detail = {
            "status": "skipped",
            "reason": "base_uncertain",
            "model": {"id": ITEM_MODEL_ID, "revision": ITEM_MODEL_REVISION},
            "score_type": "cosine_similarity",
            "thresholds": {
                "min_similarity": self.min_similarity,
                "min_margin": self.min_margin,
            },
            "candidates": [],
        }
        result["refinement"] = detail
        if result["status"] != "identified":
            return result

        # The shared decoder retains all existing format, size and EXIF checks.
        image = decode_image(image_bytes)
        try:
            scores = np.asarray(self.predictor.predict(image), dtype=np.float64)
            if (
                scores.shape != (len(ITEM_TYPES),)
                or not np.all(np.isfinite(scores))
                or np.any(scores < -1)
                or np.any(scores > 1)
            ):
                raise ValueError("Invalid similarity output.")
        except (
            ModelUnavailableError,
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
        ):
            detail.update(status="unavailable", reason="model_unavailable")
            return result

        ranked = np.argsort(-scores, kind="stable")
        best = int(ranked[0])
        item = ITEM_TYPES[best]
        similarity = float(scores[best])
        margin = similarity - float(scores[ranked[1]])
        detail["candidates"] = [
            {
                "item_type": ITEM_TYPES[int(index)].key,
                "similarity": float(scores[index]),
            }
            for index in ranked[:3]
        ]
        reason = None
        if item.category is None:
            reason = "unsupported_item"
        elif similarity < self.min_similarity:
            reason = "low_similarity"
        elif margin < self.min_margin:
            reason = "ambiguous_item"
        elif item.category != result["category"]:
            reason = "category_conflict"
        detail.update(status="uncertain" if reason else "identified", reason=reason)
        if reason is None:
            result["item_type"] = item.key
            result["item"] = item.item
        return result
