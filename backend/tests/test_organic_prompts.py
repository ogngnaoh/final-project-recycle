"""Offline checks for the isolated, opt-in broad-food prompt experiment."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from ml import build_item_embeddings as builder
from ml import item_model
from ml.adjudication import CategoryAdjudicator
from ml.errors import ModelUnavailableError
from ml.item_catalog import (
    CONTAINER_TEXT_EMBEDDINGS_PATH,
    CONTEXT_TEXT_EMBEDDINGS_PATH,
    ITEM_TYPES,
    ORGANIC_BANK_ID,
    ORGANIC_FOOD_DESCRIPTION,
    ORGANIC_ITEM_DESCRIPTIONS,
    ORGANIC_TEXT_EMBEDDINGS_PATH,
    ORGANIC_TEXT_EMBEDDINGS_SHA256,
    PROMPT_TEMPLATES,
    TEXT_EMBEDDINGS_PATH,
    TEXT_EMBEDDINGS_SHA256,
)
from ml.item_model import SiglipPredictor, _read_embeddings


@pytest.fixture(autouse=True)
def clean_profile_environment(monkeypatch):
    """Keep selection tests independent of the developer's experiment flags."""
    monkeypatch.delenv("ML_ORGANIC_PROMPTS", raising=False)
    monkeypatch.delenv("ML_CONTAINER_PROMPTS", raising=False)


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Verify tiny weights while running real preprocessing and text scoring."""
    weights = tmp_path / "encoder.onnx"
    weights.write_bytes(b"verified offline fixture")
    monkeypatch.setattr(item_model, "ITEM_MODEL_BYTES", weights.stat().st_size)
    monkeypatch.setattr(
        item_model,
        "ITEM_MODEL_SHA256",
        hashlib.sha256(weights.read_bytes()).hexdigest(),
    )
    output = np.zeros((1, 768), dtype=np.float32)
    output[0, 0] = 1
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(
            name="pixel_values", type="tensor(float)", shape=[None, 3, 224, 224]
        )
    ]
    session.get_outputs.return_value = [SimpleNamespace(name="pooler_output")]
    session.run.return_value = [output]
    factory = Mock(return_value=session)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=factory),
    )
    return weights, session, factory


def organic_vectors():
    return _read_embeddings(
        ORGANIC_TEXT_EMBEDDINGS_PATH,
        PROMPT_TEMPLATES,
        bank_id=ORGANIC_BANK_ID,
        sha256=ORGANIC_TEXT_EMBEDDINGS_SHA256,
        descriptions=ORGANIC_ITEM_DESCRIPTIONS,
    )


def test_committed_bank_broadens_one_food_row_and_preserves_every_other_vector():
    assert ORGANIC_FOOD_DESCRIPTION == (
        "food, including whole fruit or vegetables, leftovers and food scraps"
    )
    primary = _read_embeddings(
        TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES, sha256=TEXT_EMBEDDINGS_SHA256
    )
    organic = organic_vectors()
    assert primary.shape == organic.shape == (27, 768)
    for index, item in enumerate(ITEM_TYPES):
        if item.key == "food_scraps":
            assert ORGANIC_ITEM_DESCRIPTIONS[index] == ORGANIC_FOOD_DESCRIPTION
            assert not np.array_equal(primary[index], organic[index])
        else:
            assert ORGANIC_ITEM_DESCRIPTIONS[index] == item.description
            np.testing.assert_array_equal(primary[index], organic[index])


def test_builder_only_encodes_food_and_copies_exact_verified_primary(
    monkeypatch, tmp_path
):
    primary = _read_embeddings(TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES)
    replacement = np.zeros((1, 768), dtype=np.float32)
    replacement[0, 0] = 1
    build = Mock(return_value=replacement)
    monkeypatch.setattr(builder, "_build_vectors", build)
    output = tmp_path / "organic.npz"

    assert builder.build_organic_embeddings(tmp_path, output) == output

    build.assert_called_once_with(
        tmp_path, PROMPT_TEMPLATES, descriptions=[ORGANIC_FOOD_DESCRIPTION]
    )
    actual = _read_embeddings(
        output,
        PROMPT_TEMPLATES,
        bank_id=ORGANIC_BANK_ID,
        descriptions=ORGANIC_ITEM_DESCRIPTIONS,
    )
    for index, item in enumerate(ITEM_TYPES):
        expected = replacement[0] if item.key == "food_scraps" else primary[index]
        np.testing.assert_array_equal(actual[index], expected)


@pytest.mark.parametrize(
    "path",
    [
        TEXT_EMBEDDINGS_PATH,
        CONTEXT_TEXT_EMBEDDINGS_PATH,
        CONTAINER_TEXT_EMBEDDINGS_PATH,
    ],
)
def test_organic_builder_cannot_overwrite_any_existing_profile(tmp_path, path):
    before = path.read_bytes()
    with pytest.raises(ValueError, match="own output"):
        builder.build_organic_embeddings(tmp_path, path)
    assert path.read_bytes() == before


def test_container_builder_cannot_overwrite_organic_profile(tmp_path):
    before = ORGANIC_TEXT_EMBEDDINGS_PATH.read_bytes()
    with pytest.raises(ValueError, match="own output"):
        builder.build_container_embeddings(tmp_path, ORGANIC_TEXT_EMBEDDINGS_PATH)
    assert ORGANIC_TEXT_EMBEDDINGS_PATH.read_bytes() == before


def test_builder_rejects_changed_base_before_encoding(monkeypatch, tmp_path):
    source = tmp_path / "original.npz"
    source.write_bytes(TEXT_EMBEDDINGS_PATH.read_bytes() + b"changed")
    build = Mock()
    monkeypatch.setattr(builder, "_build_vectors", build)
    output = tmp_path / "organic.npz"

    with pytest.raises(ValueError, match="Unverified"):
        builder.build_organic_embeddings(tmp_path, output, primary_path=source)

    build.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("custom_output", [False, True])
def test_cli_selects_independent_organic_builder(monkeypatch, tmp_path, custom_output):
    args = ["builder", "--source-dir", str(tmp_path), "--profile", "organic"]
    output = tmp_path / "custom.npz" if custom_output else ORGANIC_TEXT_EMBEDDINGS_PATH
    if custom_output:
        args += ["--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    build = Mock()
    original = Mock()
    monkeypatch.setattr(builder, "build_organic_embeddings", build)
    monkeypatch.setattr(builder, "build_embeddings", original)

    builder.main()

    build.assert_called_once_with(tmp_path, output)
    original.assert_not_called()


@pytest.mark.parametrize(
    "environment, explicit, expected",
    [
        (None, None, False),
        ("off", None, False),
        ("on", None, True),
        ("ON", None, True),
        ("true", None, False),
        ("on", False, False),
        ("off", True, True),
    ],
)
def test_organic_profile_is_opt_in_and_immutable(
    monkeypatch, environment, explicit, expected
):
    if environment is not None:
        monkeypatch.setenv("ML_ORGANIC_PROMPTS", environment)

    predictor = SiglipPredictor(use_organic_prompts=explicit)

    assert predictor.use_organic_prompts is expected
    assert predictor.use_container_prompts is False
    assert (predictor.text_bank is not None) is expected
    monkeypatch.setenv("ML_ORGANIC_PROMPTS", "off" if expected else "on")
    assert predictor.use_organic_prompts is expected
    with pytest.raises(AttributeError):
        predictor.use_organic_prompts = not expected
    if expected:
        assert predictor.text_bank == {
            "id": ORGANIC_BANK_ID,
            "templates": list(PROMPT_TEMPLATES),
            "sha256": ORGANIC_TEXT_EMBEDDINGS_SHA256,
            "base_embeddings_sha256": TEXT_EMBEDDINGS_SHA256,
        }


@pytest.mark.parametrize(
    "organic, container", [(True, True), (None, True), (True, None), (None, None)]
)
def test_unvalidated_profile_composition_is_rejected(monkeypatch, organic, container):
    monkeypatch.setenv("ML_ORGANIC_PROMPTS", "on")
    monkeypatch.setenv("ML_CONTAINER_PROMPTS", "on")
    with pytest.raises(ValueError, match="cannot be combined"):
        SiglipPredictor(use_organic_prompts=organic, use_container_prompts=container)


@pytest.mark.parametrize("invalid", ["on", "off", 0, 1, []])
def test_explicit_organic_selection_requires_boolean(invalid):
    with pytest.raises(ValueError, match="boolean"):
        SiglipPredictor(use_organic_prompts=invalid)


def test_explicit_flags_isolate_profiles_from_both_environment_defaults(monkeypatch):
    monkeypatch.setenv("ML_ORGANIC_PROMPTS", "on")
    monkeypatch.setenv("ML_CONTAINER_PROMPTS", "on")
    original = SiglipPredictor(use_organic_prompts=False, use_container_prompts=False)
    organic = SiglipPredictor(use_organic_prompts=True, use_container_prompts=False)
    container = SiglipPredictor(use_organic_prompts=False, use_container_prompts=True)
    assert original.text_bank is None
    assert organic.text_bank["id"] == ORGANIC_BANK_ID
    assert container.text_bank["id"] != ORGANIC_BANK_ID


def test_shared_encoder_scores_organic_and_context_separately_under_concurrent_load(
    runtime,
):
    weights, _, factory = runtime
    predictor = SiglipPredictor(weights, use_organic_prompts=True)
    image = Image.new("RGB", (8, 6))
    with np.load(CONTEXT_TEXT_EMBEDDINGS_PATH, allow_pickle=False) as data:
        expected_context = data["embeddings"][:, 0]
    expected_organic = organic_vectors()[:, 0]
    factory.assert_not_called()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda context: (
                    predictor.predict_context(image)
                    if context
                    else predictor.predict(image)
                ),
                [False, True] * 8,
            )
        )

    factory.assert_called_once()
    for index, scores in enumerate(results):
        np.testing.assert_array_equal(
            scores, expected_context if index % 2 else expected_organic
        )
    np.testing.assert_array_equal(predictor.predict(image), expected_organic)
    assert predictor.text_bank["id"] == ORGANIC_BANK_ID


@pytest.mark.parametrize(
    "damage", ["missing", "digest", "primary", "container", "context", "corrupt"]
)
def test_requested_organic_bank_never_silently_uses_another_profile(
    runtime, tmp_path, damage
):
    weights, session, factory = runtime
    path = tmp_path / "organic.npz"
    if damage != "missing":
        other = {
            "primary": TEXT_EMBEDDINGS_PATH,
            "container": CONTAINER_TEXT_EMBEDDINGS_PATH,
            "context": CONTEXT_TEXT_EMBEDDINGS_PATH,
        }.get(damage, ORGANIC_TEXT_EMBEDDINGS_PATH)
        path.write_bytes(other.read_bytes())
        if damage == "digest":
            path.write_bytes(path.read_bytes() + b"changed")
        elif damage == "corrupt":
            path.write_bytes(b"not an npz")
    predictor = SiglipPredictor(
        weights, use_organic_prompts=True, organic_embeddings_path=path
    )

    with pytest.raises(ModelUnavailableError, match="load item"):
        predictor.predict(Image.new("RGB", (8, 8)))

    factory.assert_not_called()
    session.run.assert_not_called()
    assert predictor._text_embeddings is None


@pytest.mark.parametrize(
    "field",
    [
        "keys",
        "descriptions",
        "templates",
        "revision",
        "text_model_sha256",
        "bank_id",
        "base_embeddings_sha256",
    ],
)
def test_organic_metadata_is_validated_after_digest_verification(
    runtime, tmp_path, monkeypatch, field
):
    weights, session, _ = runtime
    with np.load(ORGANIC_TEXT_EMBEDDINGS_PATH, allow_pickle=False) as bank:
        data = {key: bank[key] for key in bank.files}
    data[field] = np.full(data[field].shape, "stale value")
    path = tmp_path / "organic.npz"
    np.savez(path, **data)
    monkeypatch.setattr(
        item_model,
        "ORGANIC_TEXT_EMBEDDINGS_SHA256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )

    with pytest.raises(ModelUnavailableError):
        SiglipPredictor(
            weights, use_organic_prompts=True, organic_embeddings_path=path
        ).predict(Image.new("RGB", (8, 8)))

    session.run.assert_not_called()


def test_disabled_organic_artifact_is_not_loaded_and_missing_enabled_artifact_can_retry(
    runtime, tmp_path, monkeypatch
):
    weights, _, factory = runtime
    path = tmp_path / "organic.npz"
    monkeypatch.setenv("ML_ORGANIC_PROMPTS", "on")
    original = SiglipPredictor(
        weights, use_organic_prompts=False, organic_embeddings_path=path
    )
    organic = SiglipPredictor(
        weights, use_organic_prompts=True, organic_embeddings_path=path
    )
    image = Image.new("RGB", (8, 8))
    primary = _read_embeddings(TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES)

    np.testing.assert_array_equal(original.predict(image), primary[:, 0])
    with pytest.raises(ModelUnavailableError):
        organic.predict(image)
    path.write_bytes(ORGANIC_TEXT_EMBEDDINGS_PATH.read_bytes())
    np.testing.assert_array_equal(organic.predict(image), organic_vectors()[:, 0])
    assert factory.call_count == 2


def test_unavailable_organic_bank_preserves_baseline_with_explicit_requested_provenance(
    runtime, tmp_path
):
    weights, session, _ = runtime
    image = BytesIO()
    Image.new("RGB", (8, 8)).save(image, format="PNG")
    base = {
        "status": "identified",
        "category": "paper",
        "item": "Paper item",
        "material": "Paper",
        "confidence": 0.9,
        "candidates": [{"label": "paper", "score": 0.9}],
        "model": {"id": "original"},
        "reason": None,
    }
    predictor = SiglipPredictor(
        weights,
        use_organic_prompts=True,
        organic_embeddings_path=tmp_path / "missing.npz",
    )

    result = CategoryAdjudicator(predictor).refine(image.getvalue(), base)

    for key, value in base.items():
        assert result[key] == value
    assert result["decision"]["status"] == "unavailable"
    assert result["refinement"]["status"] == "unavailable"
    assert result["decision"]["model"]["text_bank"]["id"] == ORGANIC_BANK_ID
    assert result["baseline"] == base
    session.run.assert_not_called()
