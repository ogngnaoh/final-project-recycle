"""Experimental two-view category decisions using the existing local image encoder."""

from copy import deepcopy
import math
import os

import numpy as np

from .catalog import LABELS
from .item_catalog import (
    CONTEXT_BANK_ID,
    CONTEXT_PROMPT_TEMPLATES,
    CONTEXT_TEXT_EMBEDDINGS_SHA256,
    ITEM_MODEL_FILE,
    ITEM_MODEL_ID,
    ITEM_MODEL_REVISION,
    ITEM_MODEL_SHA256,
    ITEM_TYPES,
    SIGLIP_LOGIT_BIAS,
    SIGLIP_LOGIT_SCALE,
    TEXT_MODEL_SHA256,
)
from .item_model import SiglipPredictor
from .preprocessing import decode_image

POLICY_VERSION = "siglip_two_view_v4_contextual_glass"
CROP_FRACTION = 0.85
# These descriptions expand the original material scope beyond curated item
# types. They must clear both view gates; weak evidence must not turn a former
# veto into acceptance of a confident baseline mistake (for example food/paper).
MATERIAL_ONLY_ITEM_TYPES = frozenset({"plastic_bag", "other_glass", "other_paper"})
CATEGORY_DETAILS = {
    category: (label, item, material)
    for label, category, item, material in LABELS
    if category is not None
}


def _match_score(similarity):
    """Apply the pinned SigLIP head; this is not measured classification accuracy."""
    logit = SIGLIP_LOGIT_SCALE * similarity + SIGLIP_LOGIT_BIAS
    if logit >= 0:
        return float(1 / (1 + math.exp(-logit)))
    exponential = math.exp(logit)
    return float(exponential / (1 + exponential))


# The legacy subtype-only policy remains independently usable; both policies
# deliberately enforce the same small similarity contract.
# pylint: disable=duplicate-code
def _validated_scores(values):
    scores = np.asarray(values, dtype=np.float64)
    if (
        scores.shape != (len(ITEM_TYPES),)
        or not np.all(np.isfinite(scores))
        or np.any(scores < -1)
        or np.any(scores > 1)
    ):
        raise ValueError("Invalid item similarities.")
    return scores


# pylint: enable=duplicate-code


def _category_scores(scores):
    """Maximum avoids favoring categories merely because they have more labels."""
    return {
        category: float(
            max(
                scores[index]
                for index, item in enumerate(ITEM_TYPES)
                if item.category == category
            )
        )
        for category in CATEGORY_DETAILS
    }


def _view_evidence(name, scores, min_similarity, min_margin):
    categories = _category_scores(scores)
    competitors = [
        (category, None, score) for category, score in categories.items()
    ] + [
        (None, item.key, float(scores[index]))
        for index, item in enumerate(ITEM_TYPES)
        if item.category is None
    ]
    competitors.sort(key=lambda value: -value[2])
    category, negative, similarity = competitors[0]
    margin = similarity - competitors[1][2]
    ranked = np.argsort(-scores, kind="stable")
    best_index = max(
        (
            index
            for index, item in enumerate(ITEM_TYPES)
            if (
                item.category == category
                if category is not None
                else item.key == negative
            )
        ),
        key=lambda index: scores[index],
    )
    best = ITEM_TYPES[best_index]
    subtype_margin = float(
        scores[best_index]
        - max(scores[index] for index in ranked if index != best_index)
    )
    return {
        "name": name,
        "category": category,
        "negative_item_type": negative,
        "item_type": best.key,
        "item": best.item,
        "similarity": similarity,
        "category_margin": margin,
        "subtype_margin": subtype_margin,
        "qualified": similarity >= min_similarity and margin >= min_margin,
        "category_similarities": categories,
        "candidates": [
            {
                "item_type": ITEM_TYPES[int(index)].key,
                "similarity": float(scores[index]),
            }
            for index in ranked[:3]
        ],
    }


def _baseline_category(base_result):
    if base_result.get("category") is not None:
        return base_result["category"]
    candidates = base_result.get("candidates", [])
    label = candidates[0].get("label") if candidates else None
    return next((row[1] for row in LABELS if row[0] == label), None)


class CategoryAdjudicator:  # pylint: disable=too-few-public-methods
    """Require category evidence on full-frame and automatic 85-percent views.

    These initial gates are experimental, not calibrated accuracy guarantees.
    The baseline remains available verbatim under ``baseline`` on every result.
    """

    def __init__(
        self,
        predictor=None,
        *,
        min_similarity=0.12,
        min_margin=0.02,
        enable_glass_context=True,
        context_predictor=None,
    ):
        # Shared bounds are intentionally identical to the legacy policy.
        # pylint: disable=duplicate-code
        if not math.isfinite(min_similarity) or not -1 <= min_similarity <= 1:
            raise ValueError("Minimum similarity must be finite and in [-1, 1].")
        if not math.isfinite(min_margin) or not 0 <= min_margin <= 2:
            raise ValueError("Minimum margin must be finite and in [0, 2].")
        self.predictor = predictor if predictor is not None else SiglipPredictor()
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        # pylint: enable=duplicate-code
        self.context_predictor = None
        if (
            enable_glass_context
            and os.getenv("ML_GLASS_CONTEXT", "on").lower() != "off"
        ):
            # Injected predictors opt in explicitly; the production encoder
            # shares its session across the two independently validated banks.
            if context_predictor is not None:
                self.context_predictor = context_predictor
            elif predictor is None:
                self.context_predictor = self.predictor.predict_context

    def _result(self, base_result):
        result = deepcopy(base_result)
        result["baseline"] = deepcopy(base_result)
        result.setdefault("item_type", None)
        result["confidence_source"] = "baseline_top_class"
        result["confidence_category"] = _baseline_category(base_result)
        result["decision"] = {
            "policy_version": POLICY_VERSION,
            "status": "fallback",
            "source": "baseline",
            "reason": "insufficient_evidence",
            "model": {
                "id": ITEM_MODEL_ID,
                "revision": ITEM_MODEL_REVISION,
                "artifact": ITEM_MODEL_FILE,
                "sha256": ITEM_MODEL_SHA256,
                "text_model_sha256": TEXT_MODEL_SHA256,
            },
            "thresholds": {
                "min_similarity": self.min_similarity,
                "min_margin": self.min_margin,
            },
            "score_type": "cosine_similarity",
            "views": [],
        }
        text_bank = getattr(self.predictor, "text_bank", None)
        if isinstance(text_bank, dict):
            result["decision"]["text_bank"] = deepcopy(text_bank)
            result["decision"]["model"]["text_bank"] = deepcopy(text_bank)
        return result

    @staticmethod
    def _complete(result):
        """Keep existing refinement availability checks compatible."""
        decision = result["decision"]
        result["refinement"] = {
            "status": (
                "uncertain" if decision["status"] == "fallback" else decision["status"]
            ),
            "reason": decision["reason"],
            "model": decision["model"],
            "candidates": (
                decision["views"][0]["candidates"] if decision["views"] else []
            ),
        }
        return result

    def refine(self, image_bytes: bytes, base_result: dict) -> dict:
        """Adjudicate both base states; never infer from only one available view."""
        result = self._result(base_result)
        image = decode_image(image_bytes)
        width, height = image.size
        crop_width = max(1, int(width * CROP_FRACTION))
        crop_height = max(1, int(height * CROP_FRACTION))
        left, top = (width - crop_width) // 2, (height - crop_height) // 2
        views = (
            ("full_frame", image),
            (
                "center_crop_85",
                image.crop((left, top, left + crop_width, top + crop_height)),
            ),
        )
        try:
            for name, view in views:
                scores = _validated_scores(self.predictor.predict(view))
                result["decision"]["views"].append(
                    _view_evidence(name, scores, self.min_similarity, self.min_margin)
                )
        except Exception:  # pylint: disable=broad-exception-caught
            result["decision"].update(status="unavailable", reason="model_unavailable")
            return self._complete(result)
        return self._recover_glass(self._adjudicate(result), views)

    def _recover_glass(self, primary, image_views):
        """Only reconsider abstentions whose two original winners are glass.

        This uses correlated descriptions of the same encoder, not an
        independent model or calibrated probability. Every existing accepted
        decision and every non-glass primary candidate remains unchanged.
        """
        if (
            self.context_predictor is None
            or primary["status"] != "uncertain"
            or len(primary["decision"]["views"]) != 2
            or any(view["category"] != "glass" for view in primary["decision"]["views"])
        ):
            return primary
        bank = {
            "id": CONTEXT_BANK_ID,
            "templates": list(CONTEXT_PROMPT_TEMPLATES),
            "sha256": CONTEXT_TEXT_EMBEDDINGS_SHA256,
        }
        evidence = {
            "status": "rejected",
            "bank": bank,
            "primary_decision": deepcopy(primary["decision"]),
            "views": [],
        }
        try:
            for name, image in image_views:
                scores = _validated_scores(self.context_predictor(image))
                evidence["views"].append(
                    _view_evidence(name, scores, self.min_similarity, self.min_margin)
                )
        except Exception:  # pylint: disable=broad-exception-caught
            evidence["status"] = "unavailable"
            primary["decision"]["contextual_glass"] = evidence
            return primary
        if not all(
            view["category"] == "glass" and view["qualified"]
            for view in evidence["views"]
        ):
            primary["decision"]["contextual_glass"] = evidence
            return primary
        evidence["status"] = "accepted"
        recovered = deepcopy(primary)
        decision = recovered["decision"]
        first = evidence["views"][0]
        decision.update(
            views=deepcopy(evidence["views"]),
            contextual_glass=evidence,
            text_bank=bank,
            suggested_item=first["item"],
            suggested_item_type=first["item_type"],
            suggested_category="glass",
        )
        decision["model"]["text_bank"] = bank
        recovered = self._accept(recovered)
        decision.update(
            source="siglip_contextual_glass", reason="contextual_glass_recovered"
        )
        return self._complete(recovered)

    def _adjudicate(self, result):
        decision = result["decision"]
        first, second = decision["views"]
        decision.update(
            suggested_item=first["item"],
            suggested_item_type=first["item_type"],
            suggested_category=first["category"],
        )
        both_qualified = first["qualified"] and second["qualified"]
        same_category = first["category"] == second["category"]
        if both_qualified and same_category:
            if first["category"] is None:
                return self._reject(result, "unsupported_item")
            return self._accept(result)
        different_winners = (first["category"], first["negative_item_type"]) != (
            second["category"],
            second["negative_item_type"],
        )
        if different_winners and (first["qualified"] or second["qualified"]):
            return self._reject(result, "view_disagreement")
        baseline = result["baseline"]
        if baseline["status"] == "identified" and all(
            view["category"] != baseline["category"] for view in (first, second)
        ):
            return self._reject(result, "model_disagreement")
        if baseline["status"] == "identified" and all(
            view["category"] != baseline["category"]
            or view["item_type"] in MATERIAL_ONLY_ITEM_TYPES
            for view in (first, second)
        ):
            return self._reject(result, "insufficient_material_evidence")
        return self._complete(result)

    def _accept(self, result):
        decision = result["decision"]
        first, second = decision["views"]
        category = first["category"]
        _, item, material = CATEGORY_DETAILS[category]
        specific = (
            first["item_type"] == second["item_type"]
            and first["subtype_margin"] >= self.min_margin
            and second["subtype_margin"] >= self.min_margin
        )
        baseline = result["baseline"]
        reason = "category_confirmed"
        if baseline["status"] != "identified":
            reason = "category_recovered"
        elif baseline["category"] != category:
            reason = "category_corrected"
        pooled = {
            key: min(view["category_similarities"][key] for view in (first, second))
            for key in CATEGORY_DETAILS
        }
        ranked = sorted(pooled, key=lambda key: -pooled[key])
        result.update(
            status="identified",
            category=category,
            material=material,
            # Keep the six-category UI; a reliable subtype can specialize guidance.
            item=item,
            item_type=first["item_type"] if specific else None,
            reason=None,
            confidence=_match_score(pooled[category]),
            confidence_source="siglip_image_text_match",
            confidence_type="image_text_match",
            confidence_label="Model suggestion — confirm material",
            confidence_category=category,
            model=dict(decision["model"]),
            candidates=[
                {
                    "label": CATEGORY_DETAILS[key][0],
                    "score": _match_score(pooled[key]),
                }
                for key in ranked[:3]
            ],
        )
        decision.update(
            status="identified",
            source="siglip_two_view",
            reason=reason,
            confidence_similarity=pooled[category],
            confidence_score_type="sigmoid_image_text_match",
        )
        return self._complete(result)

    def _reject(self, result, reason):
        result.update(
            status="uncertain",
            category=None,
            material=None,
            item="Unknown item",
            item_type=None,
            reason=reason,
        )
        result["decision"].update(
            status="uncertain", source="siglip_two_view", reason=reason
        )
        return self._complete(result)
