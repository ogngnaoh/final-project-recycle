"""Offline regression contracts for the local material cross-check pipeline."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import math
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from ml import __main__ as classify_cli
from ml import download_items, item_catalog as catalog, item_model
from ml.adjudication import CategoryAdjudicator
from ml.catalog import LABELS
from ml.classifier import ImageClassifier
from ml.errors import InvalidImageError, ModelUnavailableError
from ml.item_catalog import (
    ITEM_TYPES,
    ORGANIC_CONCEPTS,
    SIGLIP_LOGIT_BIAS,
    SIGLIP_LOGIT_SCALE,
)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Mock only ONNX; use real bundled banks and real file verification."""
    payload = b"pinned-image-encoder"
    model = tmp_path / "model.onnx"
    model.write_bytes(payload)
    for module in (item_model, download_items):
        monkeypatch.setattr(module, "ITEM_MODEL_BYTES", len(payload))
    monkeypatch.setattr(
        item_model, "ITEM_MODEL_SHA256", hashlib.sha256(payload).hexdigest()
    )
    paths = {}
    for name, source in (
        ("items", catalog.TEXT_EMBEDDINGS_PATH),
        ("context", catalog.CONTEXT_TEXT_EMBEDDINGS_PATH),
        ("organic", catalog.ORGANIC_TEXT_EMBEDDINGS_PATH),
    ):
        paths[name] = tmp_path / source.name
        shutil.copyfile(source, paths[name])
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(
            name="pixel_values", type="tensor(float)", shape=[None, 3, 224, 224]
        )
    ]
    session.get_outputs.return_value = [SimpleNamespace(name="pooler_output")]
    session.run.return_value = [np.ones((1, 768), dtype=np.float32)]
    factory = Mock(return_value=session)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions=SimpleNamespace,
            InferenceSession=factory,
        ),
    )
    predictor = item_model.SiglipPredictor(
        model,
        paths["items"],
        context_embeddings_path=paths["context"],
        organic_embeddings_path=paths["organic"],
    )
    return SimpleNamespace(
        model=model,
        payload=payload,
        paths=paths,
        session=session,
        factory=factory,
        predictor=predictor,
        image=Image.new("RGB", (12, 8)),
    )


@pytest.mark.parametrize("damage", ["missing", "truncated", "substitution"])
def test_exact_model_artifact_is_required_before_session_creation(runtime, damage):
    item_model.verify_item_model(runtime.model)
    if damage == "missing":
        runtime.model.unlink()
    else:
        runtime.model.write_bytes(
            runtime.payload[:-1]
            if damage == "truncated"
            else b"x" * len(runtime.payload)
        )
    with pytest.raises(ModelUnavailableError):
        runtime.predictor.predict(runtime.image)
    runtime.factory.assert_not_called()


def test_full_frame_tensor_preserves_edges_and_rgb_normalization():
    image = Image.new("RGB", (12, 4), (255, 128, 0))
    image.paste("red", (0, 0, 2, 4))
    image.paste("blue", (10, 0, 12, 4))
    tensor = item_model.preprocess_item_image(image)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
    np.testing.assert_array_equal(tensor[0, :, 112, 0], [1, -1, -1])
    np.testing.assert_array_equal(tensor[0, :, 112, -1], [-1, -1, 1])
    np.testing.assert_allclose(
        tensor[0, :, 112, 112], [1, 128 / 127.5 - 1, -1], atol=1e-7
    )


def test_concurrent_banks_share_one_session_without_replacing_each_other(runtime):
    predictor = runtime.predictor
    methods = [predictor.predict, predictor.predict_context, predictor.predict_organic]
    runtime.factory.assert_not_called()
    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(lambda method: method(runtime.image), methods * 4))
    runtime.factory.assert_called_once()
    for offset in range(0, len(results), 3):
        primary, context, organic = results[offset : offset + 3]
        assert primary.shape == context.shape == (27,) and organic.shape == (32,)
        np.testing.assert_array_equal(primary, results[0])
        np.testing.assert_array_equal(context, results[1])
        np.testing.assert_allclose(organic[:27], context, atol=1e-7)
        assert np.all(np.isfinite(organic)) and np.all(np.abs(organic) <= 1)
    with np.load(runtime.paths["items"], allow_pickle=False) as data:
        runtime.session.run.return_value = [-3 * data["embeddings"][:1]]
    assert predictor.predict(runtime.image)[0] == pytest.approx(-1, abs=1e-6)


@pytest.mark.parametrize("bank", ["items", "context", "organic"])
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_required_bank_failure_has_no_fallback_and_other_banks_stay_usable(
    runtime, bank, damage
):
    path = runtime.paths[bank]
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"invalid bank bytes")
    method = {
        "items": "predict",
        "context": "predict_context",
        "organic": "predict_organic",
    }[bank]
    with pytest.raises(ModelUnavailableError):
        getattr(runtime.predictor, method)(runtime.image)
    runtime.session.run.assert_not_called()
    if bank != "items":
        assert runtime.predictor.predict(runtime.image).shape == (27,)
    if bank == "organic":
        assert runtime.predictor.predict_context(runtime.image).shape == (27,)


@pytest.mark.parametrize(
    "field",
    [
        "keys",
        "descriptions",
        "revision",
        "templates",
        "text_model_sha256",
        "bank_id",
        "shape",
        "nonfinite",
        "norm",
    ],
)
def test_organic_bank_validates_metadata_and_vectors_even_with_matching_digest(
    runtime, monkeypatch, field
):
    path = runtime.paths["organic"]
    with np.load(path, allow_pickle=False) as bank:
        data = dict(bank)
    if field == "shape":
        data["embeddings"] = data["embeddings"][:-1]
    elif field == "nonfinite":
        data["embeddings"][0, 0] = np.nan
    elif field == "norm":
        data["embeddings"][0] = 0
    else:
        data[field] = np.asarray("incorrect metadata")
    np.savez(path, **data)
    monkeypatch.setattr(
        item_model,
        "ORGANIC_TEXT_EMBEDDINGS_SHA256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with pytest.raises(ModelUnavailableError, match="load organic"):
        runtime.predictor.predict_organic(runtime.image)
    runtime.session.run.assert_not_called()
    assert runtime.predictor.predict(runtime.image).shape == (27,)


@pytest.mark.parametrize(
    "failure",
    [
        "input_shape",
        "input_dtype",
        "output_name",
        "vector_shape",
        "nonfinite",
        "zero",
        "exception",
    ],
)
def test_bad_runtime_contract_fails_without_exposing_private_details(runtime, failure):
    session = runtime.session
    if failure == "input_shape":
        session.get_inputs.return_value[0].shape = [None, 224, 224, 3]
    elif failure == "input_dtype":
        session.get_inputs.return_value[0].type = "tensor(int64)"
    elif failure == "output_name":
        session.get_outputs.return_value[0].name = "wrong_output"
    elif failure == "exception":
        session.run.side_effect = RuntimeError("private runtime path")
    else:
        output = {
            "vector_shape": np.ones((1, 767)),
            "nonfinite": np.full((1, 768), np.inf),
            "zero": np.zeros((1, 768)),
        }
        session.run.return_value = [output[failure]]
    with pytest.raises(ModelUnavailableError) as error:
        runtime.predictor.predict_organic(runtime.image)
    assert "private runtime" not in str(error.value)
    if failure in {"input_shape", "input_dtype", "output_name"}:
        session.run.assert_not_called()


@pytest.mark.parametrize("damage", [None, "oversized", "substitution"])
def test_download_installs_only_verified_bytes_and_reuses_existing_model(
    runtime, monkeypatch, tmp_path, damage
):
    payload = runtime.payload
    if damage:
        payload = payload + b"extra" if damage == "oversized" else b"x" * len(payload)
    network = Mock(return_value=BytesIO(payload))
    monkeypatch.setattr(download_items, "urlopen", network)
    destination = tmp_path / "install" / "model.onnx"
    if damage:
        with pytest.raises((ModelUnavailableError, ValueError)):
            download_items.download_item_model(destination)
        assert not list(destination.parent.iterdir())
    else:
        assert download_items.download_item_model(destination) == destination
        assert destination.read_bytes() == payload
        assert download_items.download_item_model(destination) == destination
        assert list(destination.parent.iterdir()) == [destination]
    network.assert_called_once()


@pytest.fixture
def image_bytes():
    image = Image.new("RGB", (100, 80), "green")
    image.paste((255, 0, 0), (0, 0, 5, 80))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def baseline(category="glass", uncertain=False):
    label, _, item, material = next(row for row in LABELS if row[1] == category)
    return {
        "status": "uncertain" if uncertain else "identified",
        "category": None if uncertain else category,
        "item": "Unknown item" if uncertain else item,
        "material": None if uncertain else material,
        "confidence": 0.55 if uncertain else 0.99,
        "reason": "low_confidence" if uncertain else None,
        "candidates": [{"label": label, "score": 0.55 if uncertain else 0.99}],
        "model": {"id": "baseline-model", "revision": "baseline-revision"},
    }


def scores(items=ITEM_TYPES, **values):
    return np.array([values.get(item.key, 0.03) for item in items])


def organic_scores(**values):
    return scores(ITEM_TYPES + ORGANIC_CONCEPTS, **values)


def predictor(first, second=None):
    model = Mock()
    model.predict.side_effect = [first, first if second is None else second]
    model.predict_context.return_value = scores()
    model.predict_organic.return_value = organic_scores()
    return model


@pytest.mark.parametrize("explicit_none", [False, True])
def test_production_pipeline_is_required_even_with_obsolete_disable_setting(
    image_bytes, monkeypatch, explicit_none
):
    monkeypatch.setenv("ML_ITEM_REFINEMENT", "off")
    broad = Mock(predict=Mock(return_value=[[0.9, 0.1, 0, 0, 0, 0, 0]]))
    model = predictor(scores(plastic_bottle=0.2))
    monkeypatch.setattr("ml.classifier.OnnxPredictor", lambda: broad)
    monkeypatch.setattr("ml.adjudication.SiglipPredictor", lambda: model)
    result = ImageClassifier(**({"refiner": None} if explicit_none else {})).classify(
        image_bytes
    )
    assert result["category"] == "plastic_bottle"
    assert result["baseline"]["category"] == "metal"
    assert model.predict.call_count == 2


def test_missing_required_weights_and_invalid_images_fail_safely(
    image_bytes, monkeypatch, tmp_path
):
    monkeypatch.setenv("ML_ITEM_MODEL_PATH", str(tmp_path / "absent.onnx"))
    broad = Mock(predict=Mock(return_value=[[0.9, 0.1, 0, 0, 0, 0, 0]]))
    with pytest.raises(ModelUnavailableError, match="Material cross-check"):
        ImageClassifier(broad).classify(image_bytes)
    model = predictor(scores())
    with pytest.raises(InvalidImageError):
        CategoryAdjudicator(model).refine(b"not an image", baseline())
    model.predict.assert_not_called()
    model.predict_context.assert_not_called()
    model.predict_organic.assert_not_called()


@pytest.mark.parametrize(
    "winner,category,base,uncertain,reason",
    [
        ("beverage_can", "metal", "metal", False, "category_confirmed"),
        ("plastic_bottle", "plastic_bottle", "glass", False, "category_corrected"),
        ("paper_sheet", "paper", "paper", True, "category_recovered"),
        ("plastic_bag", "plastic_other", "plastic_other", False, "category_confirmed"),
        ("other_paper", "paper", "paper", True, "category_recovered"),
        ("other_glass", "glass", "glass", True, "category_recovered"),
    ],
)
def test_primary_acceptance_preserves_baseline_and_uses_weakest_view_score(
    image_bytes, winner, category, base, uncertain, reason
):
    original = baseline(base, uncertain)
    snapshot = deepcopy(original)
    model = predictor(scores(**{winner: 0.16}), scores(**{winner: 0.15}))
    result = CategoryAdjudicator(model).refine(image_bytes, original)
    assert (result["status"], result["category"], result["item_type"]) == (
        "identified",
        category,
        winner,
    )
    assert result["decision"]["reason"] == reason
    assert result["confidence"] == pytest.approx(
        1 / (1 + math.exp(-(SIGLIP_LOGIT_SCALE * 0.15 + SIGLIP_LOGIT_BIAS)))
    )
    assert result["confidence_source"] == "siglip_image_text_match"
    assert result["baseline"] == original == snapshot
    full, crop = [call.args[0] for call in model.predict.call_args_list]
    assert (full.mode, crop.mode, full.size, crop.size) == (
        "RGB",
        "RGB",
        (100, 80),
        (85, 68),
    )
    assert full.getpixel((0, 40)) != crop.getpixel((0, 34))
    json.dumps(result, allow_nan=False)
    result["baseline"]["candidates"][0]["score"] = 0
    assert original == snapshot


@pytest.mark.parametrize(
    "first,second,category",
    [
        ("plastic_cup", "plastic_food_container", "plastic_other"),
        ("plastic_bag", "plastic_cup", "plastic_other"),
        ("glass_bottle", "other_glass", "glass"),
    ],
)
def test_subtype_disagreement_can_accept_only_broad_material(
    image_bytes, first, second, category
):
    model = predictor(
        scores(**{first: 0.2, second: 0.195}), scores(**{first: 0.195, second: 0.2})
    )
    result = CategoryAdjudicator(model).refine(image_bytes, baseline(uncertain=True))
    assert result["category"] == category
    assert result["item_type"] is None


@pytest.mark.parametrize(
    "first,second,base,reason",
    [
        ({"glass_bottle": 0.2}, {"plastic_bottle": 0.2}, "glass", "view_disagreement"),
        ({"paper_sheet": 0.2}, {"glass_bottle": 0.1}, "glass", "view_disagreement"),
        ({"paper_sheet": 0.1}, {"food_scraps": 0.1}, "glass", "model_disagreement"),
        (
            {"other_paper": 0.11},
            {"plastic_bag": 0.09},
            "paper",
            "insufficient_material_evidence",
        ),
        (
            {"other_glass": 0.11},
            {"other_glass": 0.11},
            "glass",
            "insufficient_material_evidence",
        ),
        (
            {"plastic_bag": 0.11},
            {"plastic_bag": 0.11},
            "plastic_other",
            "insufficient_material_evidence",
        ),
        (
            {"other_paper": 0.2, "plastic_bag": 0.195},
            {"other_paper": 0.2, "plastic_bag": 0.195},
            "paper",
            "insufficient_material_evidence",
        ),
    ],
)
def test_conflicting_or_weak_material_evidence_abstains(
    image_bytes, first, second, base, reason
):
    result = CategoryAdjudicator(predictor(scores(**first), scores(**second))).refine(
        image_bytes, baseline(base)
    )
    assert (result["status"], result["category"], result["item_type"]) == (
        "uncertain",
        None,
        None,
    )
    assert result["reason"] == reason


@pytest.mark.parametrize(
    "negative", [item.key for item in ITEM_TYPES if item.category is None]
)
def test_negative_consensus_vetoes_without_accepting_a_material(image_bytes, negative):
    model = predictor(scores(**{negative: 0.3}))
    result = CategoryAdjudicator(model).refine(image_bytes, baseline("paper"))
    assert result["reason"] == "unsupported_item"
    assert result["category"] is None
    model.predict_organic.assert_not_called()


@pytest.mark.parametrize(
    "weak,second,uncertain",
    [
        ({"glass_bottle": 0.1}, {"glass_bottle": 0.1}, False),
        ({"plastic_bottle": 0.2}, {"plastic_bottle": 0.1}, True),
        (
            {"plastic_bottle": 0.2, "battery": 0.195},
            {"plastic_bottle": 0.2, "battery": 0.195},
            True,
        ),
    ],
)
def test_insufficient_evidence_preserves_original_fallback(
    image_bytes, weak, second, uncertain
):
    original = baseline("glass", uncertain)
    model = predictor(scores(**weak), scores(**second))
    result = CategoryAdjudicator(model).refine(image_bytes, original)
    assert {key: result[key] for key in original} == original
    if not uncertain:
        model.predict_organic.assert_not_called()


@pytest.mark.parametrize("stage", ["context", "organic"])
def test_recovery_requires_both_views_and_preserves_primary_evidence(
    image_bytes, stage
):
    weak = scores(**{"glass_bottle" if stage == "context" else "food_scraps": 0.09})
    model = predictor(weak)
    values = (
        [scores(glass_jar=0.16), scores(glass_jar=0.15)]
        if stage == "context"
        else [
            organic_scores(organic_fruit=0.16),
            organic_scores(organic_vegetable=0.15),
        ]
    )
    getattr(model, f"predict_{stage}").side_effect = values
    original = baseline(uncertain=True)
    result = CategoryAdjudicator(model).refine(image_bytes, original)
    category = "glass" if stage == "context" else "organic"
    assert result["category"] == category
    assert result["item_type"] == ("glass_jar" if stage == "context" else None)
    assert result["baseline"] == original
    evidence_key = "contextual_glass" if stage == "context" else "organic_recovery"
    assert (
        result["decision"][evidence_key]["primary_decision"]["views"][0]["similarity"]
        == 0.09
    )
    assert (
        result["model"] == result["decision"]["model"] == result["refinement"]["model"]
    )
    if stage == "context":
        model.predict_organic.assert_not_called()


@pytest.mark.parametrize(
    "second",
    [
        {"organic_fruit": 0.119},
        {"organic_fruit": 0.2, "paper_sheet": 0.19},
        {"organic_fruit": 0.2, "plastic_bag": 0.23},
        {"organic_fruit": 0.2, "clothing": 0.23},
    ],
)
def test_failed_organic_recovery_leaves_the_complete_response_unchanged(
    image_bytes, second
):
    weak = scores(food_scraps=0.09)
    original = baseline("organic", True)
    expected = CategoryAdjudicator(predictor(weak)).refine(image_bytes, original)
    model = predictor(weak)
    model.predict_organic.side_effect = [
        organic_scores(organic_fruit=0.2),
        organic_scores(**second),
    ]
    assert CategoryAdjudicator(model).refine(image_bytes, original) == expected


@pytest.mark.parametrize(
    "winner",
    [
        "beverage_can",
        "glass_bottle",
        "paper_sheet",
        "plastic_bottle",
        "plastic_bag",
        "food_scraps",
    ],
)
def test_recovery_never_changes_accepted_results(image_bytes, winner):
    strong = scores(**{winner: 0.2})
    original = baseline(uncertain=True)
    expected = CategoryAdjudicator(predictor(strong)).refine(image_bytes, original)
    model = predictor(strong)
    model.predict_context.side_effect = model.predict_organic.side_effect = (
        AssertionError("Must not recheck accepted results")
    )
    assert CategoryAdjudicator(model).refine(image_bytes, original) == expected
    model.predict_context.assert_not_called()
    model.predict_organic.assert_not_called()


@pytest.mark.parametrize("winner", ["plastic_bag", "background", "beverage_carton"])
def test_organic_recovery_cannot_override_a_qualified_competing_view(
    image_bytes, winner
):
    model = predictor(scores(**{winner: 0.2}), scores(food_scraps=0.1))
    result = CategoryAdjudicator(model).refine(image_bytes, baseline("organic", True))
    assert result["status"] == "uncertain"
    model.predict_organic.assert_not_called()


@pytest.mark.parametrize("stage", ["primary", "context", "organic"])
@pytest.mark.parametrize("failure", ["exception", "length", "nan"])
def test_model_failures_raise_without_mutation_or_private_details(
    image_bytes, stage, failure
):
    model = predictor(
        scores(**{"glass_bottle" if stage == "context" else "food_scraps": 0.09})
    )
    good = (
        organic_scores(organic_fruit=0.2)
        if stage == "organic"
        else scores(glass_bottle=0.2)
    )
    bad = (
        RuntimeError("private model path")
        if failure == "exception"
        else good[:-1] if failure == "length" else good * np.nan
    )
    method = model.predict if stage == "primary" else getattr(model, f"predict_{stage}")
    method.side_effect = [good, bad]
    original = baseline(uncertain=True)
    unchanged = deepcopy(original)
    with pytest.raises(ModelUnavailableError) as error:
        CategoryAdjudicator(model).refine(image_bytes, original)
    assert "private model path" not in str(error.value)
    assert original == unchanged


@pytest.mark.parametrize(
    "name,value",
    [
        ("min_similarity", -1.01),
        ("min_similarity", np.nan),
        ("min_margin", -0.01),
        ("min_margin", np.inf),
    ],
)
def test_invalid_thresholds_are_rejected(name, value):
    with pytest.raises(ValueError):
        CategoryAdjudicator(Mock(), **{name: value})


def test_inclusive_gates_and_category_max_do_not_reward_many_subtypes(image_bytes):
    values = scores(
        plastic_bottle=0.25,
        glass_bottle=0.125,
        beverage_can=0.125,
        paper_sheet=0.11,
        newspaper=0.11,
        cardboard_box=0.11,
        cardboard_tube=0.11,
    )
    result = CategoryAdjudicator(
        predictor(values), min_similarity=0.25, min_margin=0.125
    ).refine(image_bytes, baseline(uncertain=True))
    assert [entry["label"] for entry in result["candidates"]] == [
        "plastic_bottle",
        "can",
        "glass",
    ]
    assert result["decision"]["views"][0]["category_similarities"]["paper"] == 0.11


def cli_scores(item_type, score):
    values = np.full(len(ITEM_TYPES), 0.03)
    values[
        next(index for index, item in enumerate(ITEM_TYPES) if item.key == item_type)
    ] = score
    return values


@pytest.fixture
def cli_models(tmp_path, monkeypatch):
    """Use the real CLI and classifier with deterministic inference models."""
    source = tmp_path / "item.png"
    Image.new("RGB", (16, 16), "green").save(source)
    monkeypatch.setattr(sys, "argv", ["ml", str(source)])
    broad = Mock()
    broad.predict.return_value = [[0.9, 0.1, 0, 0, 0, 0, 0]]
    model = Mock()
    model.predict.return_value = cli_scores("plastic_bottle", 0.2)
    model.predict_context.return_value = cli_scores("glass_bottle", 0.2)
    monkeypatch.setattr("ml.classifier.OnnxPredictor", Mock(return_value=broad))
    monkeypatch.setattr("ml.adjudication.SiglipPredictor", Mock(return_value=model))
    return broad, model


def test_plain_cli_returns_the_joint_decision(cli_models, capsys):
    broad, model = cli_models
    classify_cli.main()
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert captured.err == ""
    assert result["category"] == "plastic_bottle"
    assert result["baseline"]["category"] == "metal"
    assert result["decision"]["reason"] == "category_corrected"
    broad.predict.assert_called_once()
    assert model.predict.call_count == 2


@pytest.mark.parametrize("failure_stage", ["cross_check", "context"])
def test_plain_cli_fails_when_required_inference_fails(
    cli_models, capsys, failure_stage
):
    _, model = cli_models
    private_failure = ModelUnavailableError("/private/model/path: failure details")
    if failure_stage == "cross_check":
        model.predict.side_effect = private_failure
    else:
        model.predict.return_value = cli_scores("glass_bottle", 0.11)
        model.predict_context.side_effect = private_failure

    with pytest.raises(SystemExit) as error:
        classify_cli.main()

    captured = capsys.readouterr()
    assert error.value.code == 1
    assert captured.out == ""
    assert "Classification error:" in captured.err
    assert "unavailable" in captured.err
    assert "private/model/path" not in captured.err


def test_bundled_text_banks_match_pinned_catalog():
    banks = (
        (
            catalog.TEXT_EMBEDDINGS_PATH,
            catalog.PROMPT_TEMPLATES,
            catalog.ITEM_TYPES,
            None,
            "6aaa6645b60b708b53d12dfa35b9e31aef75a869b88be73fdba9cce754250548",
        ),
        (
            catalog.CONTEXT_TEXT_EMBEDDINGS_PATH,
            catalog.CONTEXT_PROMPT_TEMPLATES,
            catalog.ITEM_TYPES,
            catalog.CONTEXT_BANK_ID,
            catalog.CONTEXT_TEXT_EMBEDDINGS_SHA256,
        ),
        (
            catalog.ORGANIC_TEXT_EMBEDDINGS_PATH,
            catalog.CONTEXT_PROMPT_TEMPLATES,
            catalog.ORGANIC_CONCEPTS,
            catalog.ORGANIC_BANK_ID,
            catalog.ORGANIC_TEXT_EMBEDDINGS_SHA256,
        ),
    )
    for path, templates, items, bank_id, sha256 in banks:
        vectors = item_model._read_embeddings(
            path, templates, items=items, bank_id=bank_id, sha256=sha256
        )
        assert vectors.shape == (len(items), 768)
