"""Convert raw model probabilities into a documented classification contract."""

import math
import os

import numpy as np

from .catalog import LABELS, MODEL_ID, MODEL_REVISION
from .errors import ModelUnavailableError
from .model import OnnxPredictor
from .preprocessing import preprocess_image
from .adjudication import CategoryAdjudicator

_DEFAULT_REFINER = object()


class ImageClassifier:  # pylint: disable=too-few-public-methods
    """Classify one item, abstaining for low scores and ambiguous predictions.

    Thresholds are initial heuristics, not calibrated accuracy guarantees.
    Inject a predictor exposing predict(tensor) for offline unit tests.
    """

    def __init__(
        self,
        predictor=None,
        *,
        min_confidence=0.70,
        min_margin=0.15,
        refiner=_DEFAULT_REFINER
    ):
        for value in (min_confidence, min_margin):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Thresholds must be finite numbers between 0 and 1.")
        self.predictor = predictor if predictor is not None else OnnxPredictor()
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        if refiner is _DEFAULT_REFINER:
            refiner = (
                None
                if os.getenv("ML_ITEM_REFINEMENT", "auto") == "off"
                else CategoryAdjudicator()
            )
        self.refiner = refiner

    def classify(self, image_bytes: bytes) -> dict:
        """Return JSON-compatible labels and scores; never return recycling rules."""
        tensor = preprocess_image(image_bytes)
        try:
            probabilities = np.asarray(self.predictor.predict(tensor), dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ModelUnavailableError(
                "Model returned invalid probabilities."
            ) from exc
        if (
            probabilities.shape != (1, len(LABELS))
            or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.isclose(probabilities.sum(), 1.0, atol=1e-4, rtol=0)
        ):
            raise ModelUnavailableError("Model returned invalid probabilities.")
        scores = probabilities[0]
        ranked = np.argsort(-scores, kind="stable")
        best = int(ranked[0])
        confidence = float(scores[best])
        margin = confidence - float(scores[ranked[1]])
        _, category, item, material = LABELS[best]
        reason = None
        if category is None:
            reason = "unsupported_item"
        elif confidence < self.min_confidence:
            reason = "low_confidence"
        elif margin < self.min_margin:
            reason = "ambiguous_prediction"
        result = {
            "status": "uncertain" if reason else "identified",
            "category": None if reason else category,
            "item": "Unknown item" if reason else item,
            "material": None if reason else material,
            "confidence": confidence,
            "reason": reason,
            "candidates": [
                {"label": LABELS[int(index)][0], "score": float(scores[index])}
                for index in ranked[:3]
            ],
            "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        }
        return (
            self.refiner.refine(image_bytes, result)
            if self.refiner is not None
            else result
        )
