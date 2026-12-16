"""Offline tests of the pinned item encoder, embeddings, and model installer."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from ml import download_items, item_catalog, item_model
from ml.errors import ModelUnavailableError
from ml.item_catalog import (
    CONTEXT_BANK_ID,
    CONTEXT_PROMPT_TEMPLATES,
    ITEM_MODEL_REVISION,
    ITEM_TYPES,
    ORGANIC_BANK_ID,
    ORGANIC_CONCEPTS,
    PROMPT_TEMPLATES,
    TEXT_MODEL_SHA256,
)
from ml.item_model import SiglipPredictor, preprocess_item_image, verify_item_model


@pytest.fixture
def artifact(monkeypatch, tmp_path):
    """Pin tiny real bytes so verification still exercises file hashing."""
    payload = b"tiny-pinned-item-encoder"
    digest = hashlib.sha256(payload).hexdigest()
    for module in (item_model, item_catalog, download_items):
        monkeypatch.setattr(module, "ITEM_MODEL_BYTES", len(payload), raising=False)
        monkeypatch.setattr(module, "ITEM_MODEL_SHA256", digest, raising=False)
    path = tmp_path / "encoder.onnx"
    path.write_bytes(payload)
    return path, payload


def embedding_data(items=ITEM_TYPES):
    """Orthogonal normalized text vectors make the cosine result unambiguous."""
    embeddings = np.zeros((len(items), 768), dtype=np.float32)
    for index in range(len(items)):
        embeddings[index, index] = 1
    return {
        "keys": np.asarray([item.key for item in items]),
        "revision": np.asarray(ITEM_MODEL_REVISION),
        "descriptions": np.asarray([item.description for item in items]),
        "templates": np.asarray(PROMPT_TEMPLATES),
        "embeddings": embeddings,
        "text_model_sha256": np.asarray(TEXT_MODEL_SHA256),
    }


@pytest.fixture
def embeddings_path(tmp_path):
    path = tmp_path / "text.npz"
    np.savez(path, **embedding_data())
    return path


@pytest.fixture
def runtime(monkeypatch):
    """Supply only an ONNX session boundary; execute real preprocessing/scoring."""
    output = np.zeros((1, 768), dtype=np.float32)
    output[0, 0] = 3
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(
            name="pixel_values", type="tensor(float)", shape=[None, 3, 224, 224]
        )
    ]
    session.get_outputs.return_value = [SimpleNamespace(name="pooler_output")]
    session.run.return_value = [output]
    session_factory = Mock(return_value=session)
    module = SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=session_factory
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return session, session_factory


def test_verification_accepts_exact_pinned_weights(artifact):
    path, _ = artifact
    verify_item_model(path)


@pytest.mark.parametrize("damage", ["missing", "truncated", "same_size_substitution"])
def test_verification_rejects_missing_or_changed_weights(artifact, damage):
    path, payload = artifact
    if damage == "missing":
        path.unlink()
    elif damage == "truncated":
        path.write_bytes(payload[:-1])
    else:
        path.write_bytes(b"x" * len(payload))

    with pytest.raises(ModelUnavailableError):
        verify_item_model(path)


def test_full_frame_preprocessing_preserves_rectangular_edges():
    image = Image.new("RGB", (12, 4), "green")
    image.paste((255, 0, 0), (0, 0, 2, 4))
    image.paste((0, 0, 255), (10, 0, 12, 4))

    tensor = preprocess_item_image(image)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    assert np.min(tensor) >= -1
    assert np.max(tensor) <= 1
    np.testing.assert_array_equal(tensor[0, :, 112, 0], [1, -1, -1])
    np.testing.assert_array_equal(tensor[0, :, 112, -1], [-1, -1, 1])


def test_preprocessing_uses_siglip_channel_order_and_normalization():
    image = Image.new("RGB", (7, 11), (255, 128, 0))

    tensor = preprocess_item_image(image)

    np.testing.assert_allclose(
        tensor[0, :, 100, 100], [1, 128 / 127.5 - 1, -1], atol=1e-7
    )


def test_lazy_session_is_reused_and_returns_cosine_scores(
    artifact, embeddings_path, runtime
):
    path, _ = artifact
    session, factory = runtime
    predictor = SiglipPredictor(path, embeddings_path)
    factory.assert_not_called()
    image = Image.new("RGB", (12, 8), "red")

    first = predictor.predict(image)
    second = predictor.predict(image)

    expected = np.zeros(len(ITEM_TYPES), dtype=np.float32)
    expected[0] = 1
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected)
    factory.assert_called_once()
    assert session.run.call_count == 2
    names, inputs = session.run.call_args.args
    assert names == ["pooler_output"]
    assert inputs["pixel_values"].shape == (1, 3, 224, 224)


def test_cosine_scores_preserve_negative_similarity(artifact, embeddings_path, runtime):
    path, _ = artifact
    session, _ = runtime
    session.run.return_value[0][0, 0] = -3

    scores = SiglipPredictor(path, embeddings_path).predict(Image.new("RGB", (4, 4)))

    assert scores[0] == -1
    np.testing.assert_array_equal(scores[1:], 0)


def test_concurrent_first_use_loads_only_one_session(
    artifact, embeddings_path, runtime
):
    path, _ = artifact
    _, factory = runtime
    predictor = SiglipPredictor(path, embeddings_path)
    image = Image.new("RGB", (8, 8))

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: predictor.predict(image), range(16)))

    factory.assert_called_once()
    assert len(results) == 16
    for result in results:
        assert result.shape == (len(ITEM_TYPES),)
        assert result[0] == 1


def test_missing_weights_do_not_create_runtime_session(
    tmp_path, embeddings_path, runtime
):
    _, factory = runtime
    predictor = SiglipPredictor(tmp_path / "absent.onnx", embeddings_path)

    with pytest.raises(ModelUnavailableError):
        predictor.predict(Image.new("RGB", (4, 4)))

    factory.assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    [
        "keys",
        "revision",
        "descriptions",
        "templates",
        "text_model_sha256",
        "missing_metadata",
        "shape",
        "nan",
        "infinity",
        "unnormalized",
        "zero_vector",
    ],
)
def test_invalid_or_stale_text_embeddings_are_rejected_before_inference(
    artifact, tmp_path, runtime, invalid
):
    path, _ = artifact
    session, _ = runtime
    data = embedding_data()
    if invalid in {"keys", "descriptions", "templates"}:
        data[invalid] = np.asarray(["stale catalog value"] * len(data[invalid]))
    elif invalid == "revision":
        data["revision"] = np.asarray("different-model-revision")
    elif invalid == "text_model_sha256":
        data["text_model_sha256"] = np.asarray("old-quantized-text-encoder")
    elif invalid == "missing_metadata":
        del data["descriptions"]
    elif invalid == "shape":
        data["embeddings"] = data["embeddings"][:, :-1]
    elif invalid == "nan":
        data["embeddings"][0, 0] = np.nan
    elif invalid == "infinity":
        data["embeddings"][0, 0] = np.inf
    elif invalid == "unnormalized":
        data["embeddings"][0, 0] = 2
    else:
        data["embeddings"][0] = 0
    bad_embeddings = tmp_path / "invalid-text.npz"
    np.savez(bad_embeddings, **data)
    predictor = SiglipPredictor(path, bad_embeddings)

    with pytest.raises(ModelUnavailableError):
        predictor.predict(Image.new("RGB", (4, 4)))

    session.run.assert_not_called()


@pytest.mark.parametrize("contents", [None, b"not an npz file"])
def test_unreadable_text_embeddings_have_controlled_error(
    artifact, tmp_path, runtime, contents
):
    path, _ = artifact
    embeddings = tmp_path / "unreadable.npz"
    if contents is not None:
        embeddings.write_bytes(contents)

    with pytest.raises(ModelUnavailableError, match="load item"):
        SiglipPredictor(path, embeddings).predict(Image.new("RGB", (4, 4)))


@pytest.mark.parametrize(
    "invalid",
    ["missing_input", "name", "dtype", "rank", "nhwc", "spatial_size", "output"],
)
def test_wrong_model_signature_is_rejected(artifact, embeddings_path, runtime, invalid):
    path, _ = artifact
    session, _ = runtime
    model_input = session.get_inputs.return_value[0]
    if invalid == "missing_input":
        session.get_inputs.return_value = []
    elif invalid == "name":
        model_input.name = "unexpected_input"
    elif invalid == "dtype":
        model_input.type = "tensor(int64)"
    elif invalid == "rank":
        model_input.shape = [3, 224, 224]
    elif invalid == "nhwc":
        model_input.shape = [None, 224, 224, 3]
    elif invalid == "spatial_size":
        model_input.shape = [None, 3, 384, 384]
    else:
        session.get_outputs.return_value = [SimpleNamespace(name="wrong_output")]

    with pytest.raises(ModelUnavailableError):
        SiglipPredictor(path, embeddings_path).predict(Image.new("RGB", (4, 4)))

    session.run.assert_not_called()


@pytest.mark.parametrize(
    "invalid", ["shape", "flat", "zero", "nan", "infinity", "text", "exception"]
)
def test_invalid_image_embedding_has_controlled_error(
    artifact, embeddings_path, runtime, invalid
):
    path, _ = artifact
    session, _ = runtime
    if invalid == "shape":
        session.run.return_value = [np.ones((1, 767))]
    elif invalid == "flat":
        session.run.return_value = [np.ones(768)]
    elif invalid == "zero":
        session.run.return_value = [np.zeros((1, 768))]
    elif invalid == "text":
        session.run.return_value = [["private runtime output"]]
    elif invalid == "exception":
        session.run.side_effect = RuntimeError("private runtime error")
    else:
        session.run.return_value[0][0, 0] = np.nan if invalid == "nan" else np.inf

    with pytest.raises(ModelUnavailableError, match="inference failed") as raised:
        SiglipPredictor(path, embeddings_path).predict(Image.new("RGB", (4, 4)))

    assert "private runtime" not in str(raised.value)


def test_failed_session_initialization_can_be_retried(
    artifact, embeddings_path, runtime
):
    path, _ = artifact
    session, factory = runtime
    factory.side_effect = [RuntimeError("temporary runtime failure"), session]
    predictor = SiglipPredictor(path, embeddings_path)

    with pytest.raises(ModelUnavailableError):
        predictor.predict(Image.new("RGB", (4, 4)))
    result = predictor.predict(Image.new("RGB", (4, 4)))

    assert result[0] == 1
    assert factory.call_count == 2


def context_embedding_data():
    """Use a different row ordering to reveal accidental primary-bank scoring."""
    data = embedding_data()
    data["embeddings"] = np.roll(data["embeddings"], 1, axis=0)
    data["templates"] = np.asarray(CONTEXT_PROMPT_TEMPLATES)
    data["bank_id"] = np.asarray(CONTEXT_BANK_ID)
    return data


def save_context_bank(path, data, monkeypatch):
    """Pin fixture bytes, keeping digest verification active in loader tests."""
    np.savez(path, **data)
    monkeypatch.setattr(
        item_model,
        "CONTEXT_TEXT_EMBEDDINGS_SHA256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_context_scoring_uses_separate_bank_and_the_same_session(
    artifact, embeddings_path, runtime, tmp_path, monkeypatch
):
    path, _ = artifact
    _, factory = runtime
    context_path = tmp_path / "context.npz"
    save_context_bank(context_path, context_embedding_data(), monkeypatch)
    predictor = SiglipPredictor(
        path, embeddings_path, context_embeddings_path=context_path
    )
    image = Image.new("RGB", (8, 8))

    first = predictor.predict(image)
    context = predictor.predict_context(image)
    last = predictor.predict(image)

    assert np.argmax(first) == 0
    assert np.argmax(context) == 1
    assert context[1] == 1
    np.testing.assert_array_equal(first, last)
    factory.assert_called_once()


def test_concurrent_primary_and_context_load_share_one_session(
    artifact, embeddings_path, runtime, tmp_path, monkeypatch
):
    path, _ = artifact
    _, factory = runtime
    context_path = tmp_path / "context.npz"
    save_context_bank(context_path, context_embedding_data(), monkeypatch)
    predictor = SiglipPredictor(
        path, embeddings_path, context_embeddings_path=context_path
    )
    image = Image.new("RGB", (8, 8))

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
    assert [np.argmax(value) for value in results] == [0, 1] * 8


@pytest.mark.parametrize(
    "invalid",
    [
        "keys",
        "revision",
        "descriptions",
        "templates",
        "text_model_sha256",
        "bank_id",
        "missing_metadata",
        "shape",
        "nan",
        "infinity",
        "unnormalized",
        "zero_vector",
    ],
)
def test_invalid_context_bank_does_not_replace_loaded_primary_bank(
    artifact, embeddings_path, runtime, tmp_path, monkeypatch, invalid
):
    path, _ = artifact
    session, factory = runtime
    data = context_embedding_data()
    if invalid in {"keys", "descriptions"}:
        data[invalid] = np.asarray(["stale catalog value"] * len(data[invalid]))
    elif invalid == "templates":
        data[invalid] = np.asarray(PROMPT_TEMPLATES)
    elif invalid in {"revision", "text_model_sha256", "bank_id"}:
        data[invalid] = np.asarray("wrong-bank-metadata")
    elif invalid == "missing_metadata":
        del data["bank_id"]
    elif invalid == "shape":
        data["embeddings"] = data["embeddings"][:, :-1]
    elif invalid in {"nan", "infinity"}:
        data["embeddings"][0, 0] = np.nan if invalid == "nan" else np.inf
    elif invalid == "unnormalized":
        data["embeddings"][0] *= 2
    else:
        data["embeddings"][0] = 0
    context_path = tmp_path / "invalid-context.npz"
    save_context_bank(context_path, data, monkeypatch)
    predictor = SiglipPredictor(
        path, embeddings_path, context_embeddings_path=context_path
    )
    image = Image.new("RGB", (8, 8))
    first = predictor.predict(image)

    with pytest.raises(ModelUnavailableError, match="load context"):
        predictor.predict_context(image)
    np.testing.assert_array_equal(predictor.predict(image), first)

    assert predictor._context_text_embeddings is None
    assert session.run.call_count == 2
    factory.assert_called_once()


@pytest.mark.parametrize("damage", ["missing", "wrong_digest", "corrupt_npz"])
def test_unavailable_context_is_lazy_and_does_not_disable_primary_inference(
    artifact, embeddings_path, runtime, tmp_path, monkeypatch, damage
):
    path, _ = artifact
    session, _ = runtime
    context_path = tmp_path / "context.npz"
    if damage != "missing":
        save_context_bank(context_path, context_embedding_data(), monkeypatch)
        if damage == "wrong_digest":
            context_path.write_bytes(context_path.read_bytes() + b"changed")
        else:
            context_path.write_bytes(b"not an npz")
            monkeypatch.setattr(
                item_model,
                "CONTEXT_TEXT_EMBEDDINGS_SHA256",
                hashlib.sha256(context_path.read_bytes()).hexdigest(),
            )
    predictor = SiglipPredictor(
        path, embeddings_path, context_embeddings_path=context_path
    )
    image = Image.new("RGB", (8, 8))

    assert predictor.predict(image)[0] == 1
    with pytest.raises(ModelUnavailableError, match="load context"):
        predictor.predict_context(image)
    assert predictor.predict(image)[0] == 1
    assert session.run.call_count == 2


def test_context_load_can_retry_after_artifact_becomes_available(
    artifact, embeddings_path, runtime, tmp_path, monkeypatch
):
    path, _ = artifact
    _, factory = runtime
    context_path = tmp_path / "context.npz"
    predictor = SiglipPredictor(
        path, embeddings_path, context_embeddings_path=context_path
    )
    image = Image.new("RGB", (8, 8))

    with pytest.raises(ModelUnavailableError, match="load context"):
        predictor.predict_context(image)
    save_context_bank(context_path, context_embedding_data(), monkeypatch)
    assert predictor.predict_context(image)[1] == 1
    assert predictor.predict(image)[0] == 1
    factory.assert_called_once()


def test_context_bank_cannot_be_used_as_primary_bank(
    artifact, tmp_path, runtime, monkeypatch
):
    path, _ = artifact
    session, _ = runtime
    context_path = tmp_path / "context.npz"
    save_context_bank(context_path, context_embedding_data(), monkeypatch)

    with pytest.raises(ModelUnavailableError, match="load item"):
        SiglipPredictor(path, context_path).predict(Image.new("RGB", (8, 8)))

    session.run.assert_not_called()


def organic_embedding_data():
    """Keep supplemental concept vectors separate from the 27 context rows."""
    data = embedding_data(ORGANIC_CONCEPTS)
    data["templates"] = np.asarray(CONTEXT_PROMPT_TEMPLATES)
    data["bank_id"] = np.asarray(ORGANIC_BANK_ID)
    return data


def save_organic_bank(path, data, monkeypatch):
    """Pin fixture bytes while retaining independent organic digest validation."""
    np.savez(path, **data)
    monkeypatch.setattr(
        item_model,
        "ORGANIC_TEXT_EMBEDDINGS_SHA256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


@pytest.fixture
def supplemental_banks(tmp_path, monkeypatch):
    context_path = tmp_path / "context.npz"
    organic_path = tmp_path / "organic.npz"
    save_context_bank(context_path, context_embedding_data(), monkeypatch)
    save_organic_bank(organic_path, organic_embedding_data(), monkeypatch)
    return {
        "context_embeddings_path": context_path,
        "organic_embeddings_path": organic_path,
    }


def test_organic_scoring_keeps_all_context_competitors_and_primary_unchanged(
    artifact, embeddings_path, runtime, supplemental_banks
):
    path, _ = artifact
    _, factory = runtime
    predictor = SiglipPredictor(path, embeddings_path, **supplemental_banks)
    image = Image.new("RGB", (8, 8))
    primary = predictor.predict(image)
    context = predictor.predict_context(image)

    organic = predictor.predict_organic(image)

    assert organic.shape == (len(ITEM_TYPES) + len(ORGANIC_CONCEPTS),)
    np.testing.assert_array_equal(organic[: len(ITEM_TYPES)], context)
    np.testing.assert_array_equal(organic[len(ITEM_TYPES) :], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(predictor.predict(image), primary)
    np.testing.assert_array_equal(predictor.predict_context(image), context)
    factory.assert_called_once()


def test_concurrent_primary_context_and_organic_load_share_one_session(
    artifact, embeddings_path, runtime, supplemental_banks
):
    path, _ = artifact
    _, factory = runtime
    predictor = SiglipPredictor(path, embeddings_path, **supplemental_banks)
    image = Image.new("RGB", (8, 8))
    methods = [predictor.predict, predictor.predict_context, predictor.predict_organic]

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda predict: predict(image), methods * 8))

    factory.assert_called_once()
    for offset in range(0, len(results), 3):
        primary, context, organic = results[offset : offset + 3]
        assert np.argmax(primary) == 0
        assert np.argmax(context) == 1
        np.testing.assert_array_equal(organic[: len(ITEM_TYPES)], context)
        np.testing.assert_array_equal(organic[len(ITEM_TYPES) :], [1, 0, 0, 0, 0])


@pytest.mark.parametrize(
    "invalid",
    [
        "keys",
        "descriptions",
        "revision",
        "templates",
        "text_model_sha256",
        "bank_id",
        "missing_metadata",
        "row_count",
        "shape",
        "nan",
        "infinity",
        "unnormalized",
        "zero_vector",
    ],
)
def test_invalid_organic_bank_cannot_replace_primary_or_context(
    artifact, embeddings_path, runtime, supplemental_banks, monkeypatch, invalid
):
    path, _ = artifact
    session, factory = runtime
    data = organic_embedding_data()
    if invalid in {"keys", "descriptions"}:
        data[invalid] = data[invalid][::-1]
    elif invalid == "templates":
        data[invalid] = np.asarray(PROMPT_TEMPLATES)
    elif invalid in {"revision", "text_model_sha256", "bank_id"}:
        data[invalid] = np.asarray("wrong-bank-metadata")
    elif invalid == "missing_metadata":
        del data["bank_id"]
    elif invalid == "row_count":
        data["embeddings"] = data["embeddings"][:-1]
    elif invalid == "shape":
        data["embeddings"] = data["embeddings"][:, :-1]
    elif invalid in {"nan", "infinity"}:
        data["embeddings"][0, 0] = np.nan if invalid == "nan" else np.inf
    elif invalid == "unnormalized":
        data["embeddings"][0] *= 2
    else:
        data["embeddings"][0] = 0
    save_organic_bank(supplemental_banks["organic_embeddings_path"], data, monkeypatch)
    predictor = SiglipPredictor(path, embeddings_path, **supplemental_banks)
    image = Image.new("RGB", (8, 8))
    primary = predictor.predict(image)
    context = predictor.predict_context(image)

    with pytest.raises(ModelUnavailableError, match="load organic"):
        predictor.predict_organic(image)

    assert predictor._organic_text_embeddings is None
    np.testing.assert_array_equal(predictor.predict(image), primary)
    np.testing.assert_array_equal(predictor.predict_context(image), context)
    assert session.run.call_count == 4
    factory.assert_called_once()


@pytest.mark.parametrize("damage", ["missing", "wrong_digest", "corrupt_npz"])
def test_unavailable_organic_bank_fails_without_fallback_or_disabling_other_banks(
    artifact, embeddings_path, runtime, supplemental_banks, monkeypatch, damage
):
    path, _ = artifact
    session, _ = runtime
    organic_path = supplemental_banks["organic_embeddings_path"]
    if damage == "missing":
        organic_path.unlink()
    elif damage == "wrong_digest":
        organic_path.write_bytes(organic_path.read_bytes() + b"changed")
    else:
        organic_path.write_bytes(b"not an npz")
        monkeypatch.setattr(
            item_model,
            "ORGANIC_TEXT_EMBEDDINGS_SHA256",
            hashlib.sha256(organic_path.read_bytes()).hexdigest(),
        )
    predictor = SiglipPredictor(path, embeddings_path, **supplemental_banks)
    image = Image.new("RGB", (8, 8))

    with pytest.raises(ModelUnavailableError, match="load organic"):
        predictor.predict_organic(image)
    session.run.assert_not_called()
    assert predictor.predict(image)[0] == 1
    assert predictor.predict_context(image)[1] == 1


def test_organic_load_can_retry_after_artifact_becomes_available(
    artifact, embeddings_path, runtime, supplemental_banks, monkeypatch
):
    path, _ = artifact
    _, factory = runtime
    organic_path = supplemental_banks["organic_embeddings_path"]
    organic_path.unlink()
    predictor = SiglipPredictor(path, embeddings_path, **supplemental_banks)
    image = Image.new("RGB", (8, 8))

    with pytest.raises(ModelUnavailableError, match="load organic"):
        predictor.predict_organic(image)
    save_organic_bank(organic_path, organic_embedding_data(), monkeypatch)

    assert predictor.predict_organic(image)[len(ITEM_TYPES)] == 1
    factory.assert_called_once()


def test_organic_scoring_requires_verified_context_bank(
    artifact, embeddings_path, runtime, supplemental_banks
):
    path, _ = artifact
    session, _ = runtime
    supplemental_banks["context_embeddings_path"].unlink()
    predictor = SiglipPredictor(path, embeddings_path, **supplemental_banks)

    with pytest.raises(ModelUnavailableError, match="load context"):
        predictor.predict_organic(Image.new("RGB", (8, 8)))

    assert predictor._organic_text_embeddings is None
    session.run.assert_not_called()


def test_organic_inference_failure_has_no_partial_scores_or_fallback(
    artifact, embeddings_path, runtime, supplemental_banks
):
    path, _ = artifact
    session, _ = runtime
    session.run.side_effect = RuntimeError("private runtime error")
    predictor = SiglipPredictor(path, embeddings_path, **supplemental_banks)

    with pytest.raises(ModelUnavailableError, match="inference failed") as raised:
        predictor.predict_organic(Image.new("RGB", (8, 8)))

    assert "private runtime" not in str(raised.value)


def test_existing_valid_download_is_reused_without_network(artifact, monkeypatch):
    path, payload = artifact
    network = Mock(side_effect=AssertionError("unexpected network"))
    monkeypatch.setattr(download_items, "urlopen", network)

    assert download_items.download_item_model(path) == path
    assert path.read_bytes() == payload
    network.assert_not_called()


def test_existing_corrupt_download_is_preserved_without_network(artifact, monkeypatch):
    path, payload = artifact
    corrupt = b"x" * len(payload)
    path.write_bytes(corrupt)
    network = Mock(side_effect=AssertionError("unexpected network"))
    monkeypatch.setattr(download_items, "urlopen", network)

    with pytest.raises((ModelUnavailableError, ValueError)):
        download_items.download_item_model(path)

    assert path.read_bytes() == corrupt
    network.assert_not_called()


def test_verified_download_is_installed_atomically_and_leaves_no_partial_file(
    artifact, tmp_path, monkeypatch
):
    _, payload = artifact
    destination = tmp_path / "install" / "model.onnx"

    class ObservedStream(BytesIO):
        """The final destination must not appear while bytes are downloading."""

        def read(self, size=-1):
            assert not destination.exists()
            return super().read(size)

    network = Mock(return_value=ObservedStream(payload))
    monkeypatch.setattr(download_items, "urlopen", network)

    result = download_items.download_item_model(destination)

    assert result == destination
    assert destination.read_bytes() == payload
    verify_item_model(destination)
    assert list(destination.parent.iterdir()) == [destination]
    network.assert_called_once()


@pytest.mark.parametrize("damage", ["truncated", "oversized", "wrong_digest"])
def test_bad_download_is_not_installed_and_partial_file_is_cleaned(
    artifact, tmp_path, monkeypatch, damage
):
    _, payload = artifact
    content = {
        "truncated": payload[:-1],
        "oversized": payload + b"x",
        "wrong_digest": b"x" * len(payload),
    }[damage]
    destination = tmp_path / "install" / "model.onnx"
    monkeypatch.setattr(download_items, "urlopen", Mock(return_value=BytesIO(content)))

    with pytest.raises((ModelUnavailableError, ValueError)):
        download_items.download_item_model(destination)

    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []


def test_interrupted_download_cleans_partial_file(artifact, tmp_path, monkeypatch):
    _, payload = artifact
    destination = tmp_path / "install" / "model.onnx"

    class InterruptedStream(BytesIO):
        """Deliver some bytes before an ordinary connection failure."""

        def read(self, size=-1):
            if self.tell():
                raise OSError("connection interrupted")
            return super().read(min(size, len(payload) // 2))

    monkeypatch.setattr(
        download_items, "urlopen", Mock(return_value=InterruptedStream(payload))
    )

    with pytest.raises(OSError, match="connection interrupted"):
        download_items.download_item_model(destination)

    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []
