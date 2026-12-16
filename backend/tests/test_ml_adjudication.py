"""Offline behavioral tests for experimental two-view category adjudication."""

from copy import deepcopy
from io import BytesIO
import json
import math
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from ml.adjudication import CategoryAdjudicator, POLICY_VERSION
from ml.catalog import LABELS
from ml.errors import InvalidImageError, ModelUnavailableError
from ml.item_catalog import (
    CONTAINER_BANK_ID,
    CONTAINER_TEXT_EMBEDDINGS_SHA256,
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
from ml.item_model import SiglipPredictor


@pytest.fixture
def image_bytes():
    image = Image.new("RGB", (100, 80), "green")
    image.paste((255, 0, 0), (0, 0, 5, 80))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def baseline(category="glass", *, uncertain=False, reason="low_confidence"):
    label, _, item, material = next(row for row in LABELS if row[1] == category)
    return {
        "status": "uncertain" if uncertain else "identified",
        "category": None if uncertain else category,
        "item": "Unknown item" if uncertain else item,
        "material": None if uncertain else material,
        "confidence": 0.55 if uncertain else 0.99,
        "reason": reason if uncertain else None,
        "candidates": [{"label": label, "score": 0.55 if uncertain else 0.99}],
        "model": {"id": "baseline-model", "revision": "baseline-revision"},
    }


def similarities(**values):
    scores = np.full(len(ITEM_TYPES), 0.03, dtype=np.float64)
    for key, value in values.items():
        index = next(index for index, item in enumerate(ITEM_TYPES) if item.key == key)
        scores[index] = value
    return scores


def predictor(*views):
    instance = Mock()
    instance.predict.side_effect = list(views)
    return instance


def assert_original_fields(result, original):
    for key, value in original.items():
        assert result[key] == value
    assert result["baseline"] == original
    json.dumps(result, allow_nan=False)


def test_corrects_confident_glass_error_to_plastic_with_real_match_score(image_bytes):
    original = baseline("glass")
    unchanged = deepcopy(original)
    model = predictor(
        similarities(plastic_bottle=0.14), similarities(plastic_bottle=0.13)
    )

    result = CategoryAdjudicator(model).refine(image_bytes, original)

    assert result["status"] == "identified"
    assert result["category"] == "plastic_bottle"
    assert result["material"] == "Plastic"
    assert result["item_type"] == "plastic_bottle"
    assert result["item"] == "Plastic bottle"
    assert result["reason"] is None
    expected = 1 / (1 + math.exp(-(SIGLIP_LOGIT_SCALE * 0.13 + SIGLIP_LOGIT_BIAS)))
    assert result["confidence"] == pytest.approx(expected)
    assert result["confidence"] != unchanged["confidence"]
    assert result["confidence_source"] == "siglip_image_text_match"
    assert result["confidence_type"] == "image_text_match"
    assert result["confidence_label"] == "Model suggestion — confirm material"
    assert result["confidence_category"] == "plastic_bottle"
    assert result["model"] == {
        "id": ITEM_MODEL_ID,
        "revision": ITEM_MODEL_REVISION,
        "artifact": ITEM_MODEL_FILE,
        "sha256": ITEM_MODEL_SHA256,
        "text_model_sha256": TEXT_MODEL_SHA256,
    }
    assert result["decision"]["reason"] == "category_corrected"
    assert result["decision"]["source"] == "siglip_two_view"
    assert result["decision"]["policy_version"] == POLICY_VERSION
    assert result["baseline"] == unchanged
    assert original == unchanged
    assert result["candidates"][0] == {
        "label": "plastic_bottle",
        "score": result["confidence"],
    }
    assert len(result["candidates"]) == 3
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "reason", ["low_confidence", "ambiguous_prediction", "unsupported_item"]
)
def test_recovers_uncertain_base_only_with_two_qualified_views(image_bytes, reason):
    original = baseline("paper", uncertain=True, reason=reason)
    model = predictor(similarities(paper_sheet=0.2), similarities(paper_sheet=0.19))

    result = CategoryAdjudicator(model).refine(image_bytes, original)

    assert result["status"] == "identified"
    assert result["category"] == "paper"
    assert result["item_type"] == "paper_sheet"
    assert result["decision"]["reason"] == "category_recovered"
    assert result["baseline"] == original
    assert model.predict.call_count == 2


def test_confirms_same_category_and_preserves_original_evidence(image_bytes):
    original = baseline("metal")
    model = predictor(similarities(beverage_can=0.2), similarities(beverage_can=0.2))

    result = CategoryAdjudicator(model).refine(image_bytes, original)

    assert result["decision"]["reason"] == "category_confirmed"
    assert result["category"] == "metal"
    assert result["material"] == "Metal"
    assert result["item"] == "Metal item"
    assert result["item_type"] == "beverage_can"
    assert result["candidates"][0]["label"] == "can"
    assert result["baseline"]["model"] == original["model"]
    assert result["baseline"]["confidence"] == 0.99


@pytest.mark.parametrize("outcome", ["accepted", "rejected", "fallback", "unavailable"])
def test_container_provenance_follows_actual_selected_bank_on_every_path(
    image_bytes, outcome
):
    bank = SiglipPredictor(use_container_prompts=True).text_bank
    original = baseline("paper")
    if outcome == "accepted":
        scores = similarities(plastic_food_container=0.2)
    elif outcome == "rejected":
        scores = similarities(beverage_carton=0.2)
    else:
        scores = similarities(paper_sheet=0.1)
    model = predictor(scores, scores)
    model.text_bank = deepcopy(bank)
    if outcome == "unavailable":
        model.predict.side_effect = ModelUnavailableError("private container path")

    result = CategoryAdjudicator(model).refine(image_bytes, original)

    assert result["decision"]["text_bank"] == bank
    assert result["decision"]["model"]["text_bank"] == bank
    assert bank["id"] == CONTAINER_BANK_ID
    assert bank["sha256"] == CONTAINER_TEXT_EMBEDDINGS_SHA256
    assert result["baseline"] == original
    assert result["decision"]["thresholds"] == {
        "min_similarity": 0.12,
        "min_margin": 0.02,
    }
    if outcome == "accepted":
        assert result["category"] == "plastic_other"
        assert result["model"]["text_bank"] == bank
        assert result["confidence_source"] == "siglip_image_text_match"
        assert result["candidates"][0]["score"] == result["confidence"]
    elif outcome in {"fallback", "unavailable"}:
        assert_original_fields(result, original)
        assert "text_bank" not in result["model"]
        assert result["decision"]["status"] == outcome
    else:
        assert result["status"] == "uncertain"
        assert result["item_type"] is None
    model.text_bank["id"] = "changed after prediction"
    assert result["decision"]["text_bank"] == bank
    assert "private container path" not in json.dumps(result)


def test_container_off_keeps_existing_response_provenance(image_bytes, monkeypatch):
    monkeypatch.setenv("ML_CONTAINER_PROMPTS", "on")
    scores = similarities(food_can=0.2)
    model = predictor(scores, scores)
    model.text_bank = SiglipPredictor(use_container_prompts=False).text_bank

    result = CategoryAdjudicator(model).refine(image_bytes, baseline("metal"))

    assert "text_bank" not in result["decision"]
    assert "text_bank" not in result["decision"]["model"]
    assert "text_bank" not in result["model"]


def test_glass_context_keeps_container_primary_evidence_and_uses_context_scores(
    image_bytes,
):
    primary_scores = similarities(glass_bottle=0.11, plastic_bottle=0.10)
    context_scores = similarities(glass_bottle=0.2)
    bank = SiglipPredictor(use_container_prompts=True).text_bank
    model = predictor(primary_scores, primary_scores)
    model.text_bank = bank
    context = Mock(side_effect=[context_scores, context_scores])

    result = CategoryAdjudicator(model, context_predictor=context).refine(
        image_bytes, baseline("glass", uncertain=True)
    )

    assert result["decision"]["source"] == "siglip_contextual_glass"
    assert result["model"]["text_bank"]["id"] == CONTEXT_BANK_ID
    primary = result["decision"]["contextual_glass"]["primary_decision"]
    assert primary["model"]["text_bank"] == bank
    assert primary["text_bank"] == bank
    assert primary["views"][0]["similarity"] == 0.11
    assert result["decision"]["confidence_similarity"] == 0.2


@pytest.mark.parametrize("switch_winner", [False, True])
def test_same_category_subtype_ambiguity_accepts_only_broad_category(
    image_bytes, switch_winner
):
    first = similarities(plastic_cup=0.2, plastic_food_container=0.195)
    second = (
        similarities(plastic_cup=0.195, plastic_food_container=0.2)
        if switch_winner
        else first
    )

    result = CategoryAdjudicator(predictor(first, second)).refine(
        image_bytes, baseline("glass", uncertain=True)
    )

    assert result["status"] == "identified"
    assert result["category"] == "plastic_other"
    assert result["item_type"] is None
    assert result["item"] == "Other plastic item"
    for view in result["decision"]["views"]:
        assert view["category_margin"] > 0.02
        assert view["subtype_margin"] < 0.02


def test_category_count_does_not_inflate_score_by_summing_subtypes(image_bytes):
    scores = similarities(
        paper_sheet=0.11,
        newspaper=0.11,
        cardboard_box=0.11,
        cardboard_tube=0.11,
        plastic_bottle=0.2,
    )

    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, baseline("paper")
    )

    assert result["category"] == "plastic_bottle"
    assert result["decision"]["views"][0]["category_similarities"]["paper"] == 0.11


def test_film_is_other_plastic_with_subtype_when_both_views_are_clear(image_bytes):
    scores = similarities(plastic_bag=0.14, plastic_cup=0.10)

    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, baseline("plastic_other")
    )

    assert result["status"] == "identified"
    assert result["category"] == "plastic_other"
    assert result["item"] == "Other plastic item"
    assert result["item_type"] == "plastic_bag"
    assert result["decision"]["thresholds"] == {
        "min_similarity": 0.12,
        "min_margin": 0.02,
    }


def test_film_versus_rigid_is_subtype_ambiguity_not_material_uncertainty(image_bytes):
    first = similarities(plastic_bag=0.20, plastic_cup=0.195)
    second = similarities(plastic_bag=0.195, plastic_cup=0.20)

    result = CategoryAdjudicator(predictor(first, second)).refine(
        image_bytes, baseline("glass", uncertain=True)
    )

    assert result["status"] == "identified"
    assert result["category"] == "plastic_other"
    assert result["item_type"] is None
    assert all(view["qualified"] for view in result["decision"]["views"])


def test_film_versus_glass_remains_uncertain(image_bytes):
    model = predictor(similarities(plastic_bag=0.2), similarities(glass_bottle=0.2))

    result = CategoryAdjudicator(model).refine(image_bytes, baseline("plastic_other"))

    assert result["status"] == "uncertain"
    assert result["reason"] == "view_disagreement"
    assert result["category"] is None
    assert result["item_type"] is None


def test_weak_film_evidence_does_not_recover_uncertain_material(image_bytes):
    scores = similarities(plastic_bag=0.1)
    original = baseline("plastic_other", uncertain=True)

    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, original
    )

    assert_original_fields(result, original)
    assert result["item_type"] is None


@pytest.mark.parametrize(
    "item_type,category", [("other_paper", "paper"), ("other_glass", "glass")]
)
def test_material_objects_are_not_rejected_for_different_disposal_rules(
    image_bytes, item_type, category
):
    scores = similarities(**{item_type: 0.2})
    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, baseline(category, uncertain=True)
    )
    assert result["status"] == "identified"
    assert result["category"] == category
    assert result["item_type"] == item_type


@pytest.mark.parametrize(
    "item_type,category",
    [
        ("other_paper", "paper"),
        ("other_glass", "glass"),
        ("plastic_bag", "plastic_other"),
    ],
)
def test_weak_expanded_material_match_cannot_endorse_confident_baseline(
    image_bytes, item_type, category
):
    scores = similarities(**{item_type: 0.11})
    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, baseline(category)
    )
    assert result["status"] == "uncertain"
    assert result["category"] is None
    assert result["reason"] == "insufficient_material_evidence"


def test_paper_candidate_and_plastic_bag_do_not_restore_food_as_paper(image_bytes):
    model = predictor(similarities(other_paper=0.11), similarities(plastic_bag=0.09))
    result = CategoryAdjudicator(model).refine(image_bytes, baseline("paper"))
    assert result["status"] == "uncertain"
    assert result["reason"] == "insufficient_material_evidence"


def test_expanded_material_with_high_similarity_but_small_margin_still_abstains(
    image_bytes,
):
    scores = similarities(other_paper=0.2, plastic_bag=0.195)
    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, baseline("paper")
    )
    assert result["status"] == "uncertain"
    assert result["reason"] == "insufficient_material_evidence"


def test_existing_item_evidence_retains_legacy_weak_baseline_fallback(image_bytes):
    original = baseline("glass")
    model = predictor(similarities(glass_bottle=0.1), similarities(other_glass=0.11))
    result = CategoryAdjudicator(model).refine(image_bytes, original)
    assert_original_fields(result, original)
    assert result["decision"]["status"] == "fallback"


def test_context_recovers_only_glass_and_preserves_primary_evidence(image_bytes):
    weak = similarities(glass_bottle=0.11, plastic_bottle=0.10)
    context = Mock(
        side_effect=[similarities(glass_jar=0.16), similarities(glass_jar=0.15)]
    )
    original = baseline("organic")
    result = CategoryAdjudicator(
        predictor(weak, weak), context_predictor=context
    ).refine(image_bytes, original)

    assert result["status"] == "identified"
    assert result["category"] == "glass"
    assert result["item_type"] == "glass_jar"
    assert result["baseline"] == original
    decision = result["decision"]
    assert decision["reason"] == "contextual_glass_recovered"
    assert decision["source"] == "siglip_contextual_glass"
    evidence = decision["contextual_glass"]
    assert evidence["status"] == "accepted"
    assert evidence["primary_decision"]["reason"] == "model_disagreement"
    assert evidence["primary_decision"]["views"][0]["similarity"] == 0.11
    assert decision["views"][0]["similarity"] == 0.16
    assert decision["suggested_item_type"] == "glass_jar"
    expected = 1 / (1 + math.exp(-(SIGLIP_LOGIT_SCALE * 0.15 + SIGLIP_LOGIT_BIAS)))
    assert result["confidence"] == pytest.approx(expected)
    assert result["candidates"][0] == {"label": "glass", "score": result["confidence"]}
    assert (
        result["model"]["text_bank"]
        == evidence["bank"]
        == {
            "id": CONTEXT_BANK_ID,
            "templates": list(CONTEXT_PROMPT_TEMPLATES),
            "sha256": CONTEXT_TEXT_EMBEDDINGS_SHA256,
        }
    )
    assert result["refinement"]["reason"] == decision["reason"]
    assert result["model"] == decision["model"] == result["refinement"]["model"]
    assert context.call_count == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "first,second,base",
    [
        # Accepted glass, including a weak baseline fallback, is untouched.
        ("glass_bottle", "glass_bottle", "glass"),
        ("plastic_bottle", "plastic_bottle", None),
        ("glass_bottle", "plastic_bottle", None),
        ("paper_sheet", "glass_bottle", None),
    ],
)
def test_context_never_overrides_accepted_or_non_glass_primary(
    image_bytes, first, second, base
):
    scores = [similarities(**{first: 0.11}), similarities(**{second: 0.11})]
    original = baseline(base or "glass", uncertain=base is None)
    expected = CategoryAdjudicator(predictor(*scores)).refine(image_bytes, original)
    context = Mock(return_value=similarities(glass_bottle=0.3))
    result = CategoryAdjudicator(predictor(*scores), context_predictor=context).refine(
        image_bytes, original
    )
    assert result == expected
    context.assert_not_called()


@pytest.mark.parametrize(
    "second",
    [
        similarities(glass_bottle=0.119),
        similarities(glass_bottle=0.2, plastic_bottle=0.19),
        similarities(plastic_bottle=0.2),
        similarities(ceramic=0.2),
    ],
)
def test_context_requires_two_qualified_glass_views(image_bytes, second):
    weak = similarities(glass_bottle=0.11)
    original = baseline("glass", uncertain=True)
    expected = CategoryAdjudicator(predictor(weak, weak)).refine(image_bytes, original)
    context = Mock(side_effect=[similarities(glass_bottle=0.2), second])
    result = CategoryAdjudicator(
        predictor(weak, weak), context_predictor=context
    ).refine(image_bytes, original)
    evidence = result["decision"].pop("contextual_glass")
    assert evidence["status"] == "rejected"
    assert result == expected


@pytest.mark.parametrize(
    "bad_output",
    [
        ModelUnavailableError("context unavailable"),
        np.full(len(ITEM_TYPES), np.nan),
        [0.1],
    ],
)
def test_context_failure_preserves_primary_abstention(image_bytes, bad_output):
    weak = similarities(glass_bottle=0.11)
    original = baseline("glass", uncertain=True)
    expected = CategoryAdjudicator(predictor(weak, weak)).refine(image_bytes, original)
    context = Mock(side_effect=[similarities(glass_bottle=0.2), bad_output])
    result = CategoryAdjudicator(
        predictor(weak, weak), context_predictor=context
    ).refine(image_bytes, original)
    evidence = result["decision"].pop("contextual_glass")
    assert evidence["status"] == "unavailable"
    assert result == expected


def test_context_subtype_disagreement_accepts_broad_glass_only(image_bytes):
    weak = similarities(glass_bottle=0.11)
    context = Mock(
        side_effect=[similarities(glass_bottle=0.2), similarities(other_glass=0.2)]
    )
    result = CategoryAdjudicator(
        predictor(weak, weak), context_predictor=context
    ).refine(image_bytes, baseline("paper", uncertain=True))
    assert result["category"] == "glass"
    assert result["item_type"] is None


@pytest.mark.parametrize("disable_with_env", [False, True])
def test_context_can_be_disabled_without_changing_primary(
    image_bytes, monkeypatch, disable_with_env
):
    weak = similarities(glass_bottle=0.11)
    context = Mock(return_value=similarities(glass_bottle=0.2))
    if disable_with_env:
        monkeypatch.setenv("ML_GLASS_CONTEXT", "off")
    result = CategoryAdjudicator(
        predictor(weak, weak),
        context_predictor=context,
        enable_glass_context=disable_with_env,
    ).refine(image_bytes, baseline("glass", uncertain=True))
    assert result["status"] == "uncertain"
    assert "contextual_glass" not in result["decision"]
    context.assert_not_called()


@pytest.mark.parametrize(
    "item_type",
    [
        "beverage_can",
        "glass_bottle",
        "paper_sheet",
        "plastic_bottle",
        "plastic_cup",
        "food_scraps",
    ],
)
def test_context_leaves_every_strong_accepted_category_unchanged(
    image_bytes, item_type
):
    strong = similarities(**{item_type: 0.2})
    original = baseline("glass", uncertain=True)
    expected = CategoryAdjudicator(predictor(strong, strong)).refine(
        image_bytes, original
    )
    context = Mock()
    result = CategoryAdjudicator(
        predictor(strong, strong), context_predictor=context
    ).refine(image_bytes, original)
    assert result == expected
    context.assert_not_called()


def test_primary_model_failure_does_not_trigger_context(image_bytes):
    context = Mock()
    result = CategoryAdjudicator(
        predictor(similarities(glass_bottle=0.1), ModelUnavailableError("offline")),
        context_predictor=context,
    ).refine(image_bytes, baseline("glass", uncertain=True))
    assert result["decision"]["status"] == "unavailable"
    context.assert_not_called()


def test_default_context_uses_the_same_predictor_instance(monkeypatch):
    model = Mock()
    monkeypatch.delenv("ML_GLASS_CONTEXT", raising=False)
    monkeypatch.setattr("ml.adjudication.SiglipPredictor", lambda: model)
    adjudicator = CategoryAdjudicator()
    assert adjudicator.predictor is model
    assert adjudicator.context_predictor == model.predict_context


@pytest.mark.parametrize(
    "item_type,category", [("other_paper", "paper"), ("other_glass", "glass")]
)
def test_expanded_material_still_requires_two_qualified_views(
    image_bytes, item_type, category
):
    model = predictor(
        similarities(**{item_type: 0.2}), similarities(**{item_type: 0.11})
    )
    result = CategoryAdjudicator(model).refine(image_bytes, baseline(category))
    assert result["status"] == "uncertain"
    assert result["item_type"] is None


def test_both_views_must_clear_the_gate(image_bytes):
    original = baseline("plastic_bottle", uncertain=True)
    model = predictor(
        similarities(plastic_bottle=0.2), similarities(plastic_bottle=0.1)
    )

    result = CategoryAdjudicator(model).refine(image_bytes, original)

    assert_original_fields(result, original)
    assert result["decision"]["status"] == "fallback"


def test_qualified_views_disagreeing_with_each_other_abstain(image_bytes):
    model = predictor(similarities(glass_bottle=0.2), similarities(plastic_bottle=0.2))

    result = CategoryAdjudicator(model).refine(image_bytes, baseline("glass"))

    assert result["status"] == "uncertain"
    assert result["reason"] == "view_disagreement"
    assert result["category"] is None
    assert result["material"] is None
    assert result["item_type"] is None
    assert result["confidence_source"] == "baseline_top_class"
    assert result["confidence_category"] == "glass"


def test_one_qualified_conflicting_view_is_enough_to_abstain(image_bytes):
    model = predictor(similarities(paper_sheet=0.2), similarities(glass_bottle=0.1))

    result = CategoryAdjudicator(model).refine(image_bytes, baseline("glass"))

    assert result["status"] == "uncertain"
    assert result["reason"] == "view_disagreement"


def test_two_weak_views_conflicting_with_identified_base_do_not_keep_confident_error(
    image_bytes,
):
    model = predictor(similarities(paper_sheet=0.1), similarities(food_scraps=0.1))

    result = CategoryAdjudicator(model).refine(image_bytes, baseline("glass"))

    assert result["status"] == "uncertain"
    assert result["reason"] == "model_disagreement"
    assert result["item"] == "Unknown item"


def test_weak_agreeing_evidence_preserves_original_identified_base(image_bytes):
    original = baseline("glass")
    scores = similarities(glass_bottle=0.1)

    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, original
    )

    assert_original_fields(result, original)
    assert result["decision"]["source"] == "baseline"
    assert result["confidence_source"] == "baseline_top_class"


@pytest.mark.parametrize(
    "negative", [item.key for item in ITEM_TYPES if item.category is None]
)
def test_strong_negative_consensus_vetoes_base_without_accepting_suggestion(
    image_bytes, negative
):
    scores = similarities(**{negative: 0.3})

    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, baseline("paper")
    )

    assert result["status"] == "uncertain"
    assert result["reason"] == "unsupported_item"
    assert result["category"] is None
    assert result["material"] is None
    assert result["item_type"] is None
    assert result["decision"]["suggested_item_type"] == negative
    assert result["decision"]["suggested_item"]
    assert result["decision"]["suggested_category"] is None


def test_negative_competitor_prevents_acceptance_when_too_close(image_bytes):
    original = baseline("plastic_bottle", uncertain=True)
    scores = similarities(plastic_bottle=0.2, battery=0.195)

    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, original
    )

    assert_original_fields(result, original)
    assert result["item_type"] is None


def test_two_views_are_rgb_and_crop_retains_85_percent_of_both_dimensions(image_bytes):
    scores = similarities(paper_sheet=0.2)
    model = predictor(scores, scores)

    result = CategoryAdjudicator(model).refine(image_bytes, baseline("paper"))

    full, crop = [call.args[0] for call in model.predict.call_args_list]
    assert full.mode == crop.mode == "RGB"
    assert full.size == (100, 80)
    assert crop.size == (85, 68)
    assert full.getpixel((0, 40)) == (255, 0, 0)
    assert crop.getpixel((0, 34)) == (0, 128, 0)
    assert [view["name"] for view in result["decision"]["views"]] == [
        "full_frame",
        "center_crop_85",
    ]


@pytest.mark.parametrize("failed_view", [0, 1])
def test_unavailable_view_preserves_base_and_never_leaks_exception(
    image_bytes, failed_view
):
    scores = similarities(plastic_bottle=0.2)
    failure = ModelUnavailableError("private model path and details")
    model = (
        predictor(failure, scores) if failed_view == 0 else predictor(scores, failure)
    )
    original = baseline("glass")

    result = CategoryAdjudicator(model).refine(image_bytes, original)

    assert_original_fields(result, original)
    assert result["decision"]["status"] == "unavailable"
    assert result["refinement"]["status"] == "unavailable"
    assert "private model path" not in json.dumps(result)


@pytest.mark.parametrize(
    "invalid", ["empty", "batch", "length", "nan", "infinity", "high", "low", "text"]
)
def test_invalid_numeric_outputs_preserve_base_with_unavailable_metadata(
    image_bytes, invalid
):
    scores = similarities(plastic_bottle=0.2)
    if invalid == "empty":
        scores = []
    elif invalid == "batch":
        scores = scores[None, :]
    elif invalid == "length":
        scores = scores[:-1]
    elif invalid == "text":
        scores = ["private model output"] * len(ITEM_TYPES)
    else:
        scores[0] = {"nan": np.nan, "infinity": np.inf, "high": 1.01, "low": -1.01}[
            invalid
        ]
    original = baseline("paper", uncertain=True)

    result = CategoryAdjudicator(predictor(scores)).refine(image_bytes, original)

    assert_original_fields(result, original)
    assert result["decision"]["status"] == "unavailable"
    assert "private model output" not in json.dumps(result)


@pytest.mark.parametrize(
    "name,value",
    [
        ("min_similarity", -1.01),
        ("min_similarity", 1.01),
        ("min_similarity", np.nan),
        ("min_similarity", np.inf),
        ("min_margin", -0.01),
        ("min_margin", 2.01),
        ("min_margin", np.nan),
        ("min_margin", np.inf),
    ],
)
def test_invalid_thresholds_fail_at_configuration(name, value):
    with pytest.raises(ValueError):
        CategoryAdjudicator(Mock(), **{name: value})


def test_gate_boundaries_are_inclusive_and_tied_candidates_use_stable_labels(
    image_bytes,
):
    scores = similarities(plastic_bottle=0.25, glass_bottle=0.125, beverage_can=0.125)

    result = CategoryAdjudicator(
        predictor(scores, scores), min_similarity=0.25, min_margin=0.125
    ).refine(image_bytes, baseline("glass", uncertain=True))

    assert result["status"] == "identified"
    assert [entry["label"] for entry in result["candidates"]] == [
        "plastic_bottle",
        "can",
        "glass",
    ]


def test_original_snapshot_and_candidates_are_not_mutated_or_aliased(image_bytes):
    original = baseline("glass")
    copied = deepcopy(original)
    scores = similarities(plastic_bottle=0.2)

    result = CategoryAdjudicator(predictor(scores, scores)).refine(
        image_bytes, original
    )
    result["baseline"]["candidates"][0]["score"] = 0

    assert original == copied


def test_invalid_image_is_rejected_before_either_model_view():
    model = Mock()
    with pytest.raises(InvalidImageError):
        CategoryAdjudicator(model).refine(b"not an image", baseline())
    model.predict.assert_not_called()
