"""Verify reproducible profile selection, template grouping, and bank isolation."""

import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ml import build_item_embeddings as builder
from ml.item_catalog import (
    CONTEXT_BANK_ID,
    CONTEXT_PROMPT_TEMPLATES,
    CONTEXT_TEXT_EMBEDDINGS_PATH,
    CONTEXT_TEXT_EMBEDDINGS_SHA256,
    ITEM_TYPES,
    ORGANIC_BANK_ID,
    ORGANIC_CONCEPTS,
    ORGANIC_TEXT_EMBEDDINGS_PATH,
    ORGANIC_TEXT_EMBEDDINGS_SHA256,
    PROMPT_TEMPLATES,
    TEXT_EMBEDDINGS_PATH,
)
from ml.item_model import _read_embeddings


@pytest.mark.parametrize(
    "items,templates",
    [
        (ITEM_TYPES, PROMPT_TEMPLATES),
        (ITEM_TYPES, CONTEXT_PROMPT_TEMPLATES),
        (ORGANIC_CONCEPTS, CONTEXT_PROMPT_TEMPLATES),
    ],
)
def test_tokenizer_keeps_every_item_and_template_in_fixed_order(
    monkeypatch, tmp_path, items, templates
):
    tokenizer = Mock()
    tokenizer.encode_batch.side_effect = lambda prompts: [
        SimpleNamespace(ids=[index] * 64) for index, _ in enumerate(prompts)
    ]
    factory = Mock(return_value=tokenizer)
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=factory)),
    )

    tokens = builder._tokenize_prompts(tmp_path, templates, items=items)

    expected = [
        template.format(item.description) for item in items for template in templates
    ]
    tokenizer.encode_batch.assert_called_once_with(expected)
    tokenizer.enable_padding.assert_called_once_with(
        length=64, pad_id=0, pad_token="<pad>"
    )
    tokenizer.enable_truncation.assert_called_once_with(max_length=64)
    assert tokens.shape == (len(items) * len(templates), 64)
    assert tokens.dtype == np.int64
    np.testing.assert_array_equal(tokens[:, 0], np.arange(len(expected)))


@pytest.mark.parametrize("templates", [PROMPT_TEMPLATES, CONTEXT_PROMPT_TEMPLATES])
def test_template_vectors_are_normalized_before_ensemble_averaging(templates):
    count = len(templates)
    output = np.zeros((count, 768), dtype=np.float32)
    for index in range(count):
        output[index, index] = index + 1
    session = Mock()
    session.run.return_value = [output]
    tokens = np.zeros((2 * count, 64), dtype=np.int64)

    vectors = builder._encode_vectors(session, tokens, templates)

    expected = np.zeros(768)
    expected[:count] = 1 / np.sqrt(count)
    np.testing.assert_allclose(vectors, np.stack([expected, expected]), atol=1e-7)
    assert session.run.call_count == 2
    assert all(
        call.args[1]["input_ids"].shape == (count, 64)
        for call in session.run.call_args_list
    )


@pytest.mark.parametrize("invalid", ["shape", "nan", "zero", "cancelling"])
def test_invalid_encoder_outputs_cannot_create_a_bank(invalid):
    session = Mock()
    output = np.zeros((2, 768), dtype=np.float32)
    output[:, 0] = 1
    if invalid == "shape":
        output = output[:, :-1]
    elif invalid == "nan":
        output[0, 0] = np.nan
    elif invalid == "zero":
        output[0] = 0
    else:
        output[1, 0] = -1
    session.run.return_value = [output]

    with pytest.raises(ValueError):
        builder._encode_vectors(session, np.zeros((2, 64), dtype=np.int64))


@pytest.mark.parametrize("source_name", [builder.TEXT_MODEL_FILE, "tokenizer.json"])
def test_source_corruption_is_rejected_before_encoding(
    monkeypatch, tmp_path, source_name
):
    payload = b"pinned-source"
    expected = (len(payload), hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(
        builder,
        "SOURCE_FILES",
        {builder.TEXT_MODEL_FILE: expected, "tokenizer.json": expected},
    )
    for name in builder.SOURCE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    (tmp_path / source_name).write_bytes(b"edited-source")
    tokenize = Mock()
    monkeypatch.setattr(builder, "_tokenize_prompts", tokenize)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    destination = tmp_path / "vectors.npz"

    with pytest.raises(ValueError, match="Unverified source artifact"):
        builder.build_embeddings(tmp_path, destination)

    tokenize.assert_not_called()
    assert not destination.exists()


@pytest.mark.parametrize("profile", ["items", "context", "organic"])
def test_builder_saves_profile_metadata_and_preserves_other_bank(
    monkeypatch, tmp_path, profile
):
    templates = PROMPT_TEMPLATES if profile == "items" else CONTEXT_PROMPT_TEMPLATES
    items = ORGANIC_CONCEPTS if profile == "organic" else ITEM_TYPES
    bank_id = {"items": None, "context": CONTEXT_BANK_ID, "organic": ORGANIC_BANK_ID}[
        profile
    ]
    count = len(templates)
    output = np.zeros((count, 768), dtype=np.float32)
    output[:, 0] = 1
    session = Mock()
    session.run.return_value = [output]
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions=SimpleNamespace, InferenceSession=Mock(return_value=session)
        ),
    )
    verify = Mock()
    monkeypatch.setattr(builder, "_verify_sources", verify)
    tokenize = Mock(return_value=np.zeros((len(items) * count, 64), dtype=np.int64))
    monkeypatch.setattr(builder, "_tokenize_prompts", tokenize)
    destination = tmp_path / profile / "vectors.npz"
    other = tmp_path / "other-bank.npz"
    other.write_bytes(b"preserve-other-bank")

    kwargs = (
        {"templates": templates, "bank_id": bank_id, "items": items}
        if profile != "items"
        else {}
    )
    assert builder.build_embeddings(tmp_path, destination, **kwargs) == destination

    assert other.read_bytes() == b"preserve-other-bank"
    verify.assert_called_once_with(tmp_path)
    tokenize.assert_called_once_with(tmp_path, templates, items=items)
    vectors = _read_embeddings(destination, templates, bank_id=bank_id, items=items)
    assert vectors.shape == (len(items), 768)
    with np.load(destination, allow_pickle=False) as data:
        assert ("bank_id" in data) == (bank_id is not None)
        np.testing.assert_array_equal(data["templates"], templates)
        np.testing.assert_array_equal(data["keys"], [item.key for item in items])
        np.testing.assert_array_equal(
            data["descriptions"], [item.description for item in items]
        )


@pytest.mark.parametrize("profile", [None, "context", "organic"])
def test_cli_selects_profile_specific_default_path(monkeypatch, tmp_path, profile):
    args = ["build_item_embeddings", "--source-dir", str(tmp_path)]
    if profile is not None:
        args += ["--profile", profile]
    monkeypatch.setattr(sys, "argv", args)
    build = Mock()
    monkeypatch.setattr(builder, "build_embeddings", build)

    builder.main()

    expected = {
        None: (TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES, None, ITEM_TYPES),
        "context": (
            CONTEXT_TEXT_EMBEDDINGS_PATH,
            CONTEXT_PROMPT_TEMPLATES,
            CONTEXT_BANK_ID,
            ITEM_TYPES,
        ),
        "organic": (
            ORGANIC_TEXT_EMBEDDINGS_PATH,
            CONTEXT_PROMPT_TEMPLATES,
            ORGANIC_BANK_ID,
            ORGANIC_CONCEPTS,
        ),
    }
    destination, templates, bank_id, items = expected[profile]
    build.assert_called_once_with(
        tmp_path,
        destination,
        templates=templates,
        bank_id=bank_id,
        items=items,
    )


def test_committed_banks_preserve_primary_bytes_and_verify_context_provenance():
    assert hashlib.sha256(TEXT_EMBEDDINGS_PATH.read_bytes()).hexdigest() == (
        "6aaa6645b60b708b53d12dfa35b9e31aef75a869b88be73fdba9cce754250548"
    )
    assert CONTEXT_PROMPT_TEMPLATES == PROMPT_TEMPLATES + (
        "a person holding {}.",
        "a close-up photo of {}.",
    )
    primary = _read_embeddings(TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES)
    context = _read_embeddings(
        CONTEXT_TEXT_EMBEDDINGS_PATH,
        CONTEXT_PROMPT_TEMPLATES,
        bank_id=CONTEXT_BANK_ID,
        sha256=CONTEXT_TEXT_EMBEDDINGS_SHA256,
    )
    assert primary.shape == context.shape == (len(ITEM_TYPES), 768)
    assert not np.array_equal(primary, context)
    organic = _read_embeddings(
        ORGANIC_TEXT_EMBEDDINGS_PATH,
        CONTEXT_PROMPT_TEMPLATES,
        bank_id=ORGANIC_BANK_ID,
        sha256=ORGANIC_TEXT_EMBEDDINGS_SHA256,
        items=ORGANIC_CONCEPTS,
    )
    assert organic.shape == (len(ORGANIC_CONCEPTS), 768)
