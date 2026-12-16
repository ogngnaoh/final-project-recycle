"""Verify reproducible profile selection, template grouping, and bank isolation."""

import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ml import build_item_embeddings as builder
from ml.item_catalog import (
    CONTAINER_BANK_ID,
    CONTAINER_DESCRIPTION_OVERRIDES,
    CONTAINER_ITEM_DESCRIPTIONS,
    CONTAINER_TEXT_EMBEDDINGS_PATH,
    CONTAINER_TEXT_EMBEDDINGS_SHA256,
    CONTEXT_BANK_ID,
    CONTEXT_PROMPT_TEMPLATES,
    CONTEXT_TEXT_EMBEDDINGS_PATH,
    CONTEXT_TEXT_EMBEDDINGS_SHA256,
    ITEM_TYPES,
    PROMPT_TEMPLATES,
    TEXT_EMBEDDINGS_PATH,
    TEXT_EMBEDDINGS_SHA256,
)
from ml.item_model import _read_embeddings


@pytest.mark.parametrize("templates", [PROMPT_TEMPLATES, CONTEXT_PROMPT_TEMPLATES])
def test_tokenizer_keeps_every_item_and_template_in_fixed_order(
    monkeypatch, tmp_path, templates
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

    tokens = builder._tokenize_prompts(tmp_path, templates)

    expected = [
        template.format(item.description)
        for item in ITEM_TYPES
        for template in templates
    ]
    tokenizer.encode_batch.assert_called_once_with(expected)
    tokenizer.enable_padding.assert_called_once_with(
        length=64, pad_id=0, pad_token="<pad>"
    )
    tokenizer.enable_truncation.assert_called_once_with(max_length=64)
    assert tokens.shape == (len(ITEM_TYPES) * len(templates), 64)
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


@pytest.mark.parametrize("profile", ["items", "context"])
def test_builder_saves_profile_metadata_and_preserves_other_bank(
    monkeypatch, tmp_path, profile
):
    context = profile == "context"
    templates = CONTEXT_PROMPT_TEMPLATES if context else PROMPT_TEMPLATES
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
    monkeypatch.setattr(builder, "_verify_sources", Mock())
    tokenize = Mock(
        return_value=np.zeros((len(ITEM_TYPES) * count, 64), dtype=np.int64)
    )
    monkeypatch.setattr(builder, "_tokenize_prompts", tokenize)
    destination = tmp_path / profile / "vectors.npz"
    other = tmp_path / "other-bank.npz"
    other.write_bytes(b"preserve-other-bank")

    kwargs = {"templates": templates, "bank_id": CONTEXT_BANK_ID} if context else {}
    assert builder.build_embeddings(tmp_path, destination, **kwargs) == destination

    assert other.read_bytes() == b"preserve-other-bank"
    tokenize.assert_called_once_with(tmp_path, templates)
    vectors = _read_embeddings(
        destination, templates, bank_id=CONTEXT_BANK_ID if context else None
    )
    assert vectors.shape == (len(ITEM_TYPES), 768)
    with np.load(destination, allow_pickle=False) as data:
        assert ("bank_id" in data) == context
        np.testing.assert_array_equal(data["templates"], templates)


@pytest.mark.parametrize("profile", [None, "context"])
def test_cli_selects_profile_specific_default_path(monkeypatch, tmp_path, profile):
    args = ["build_item_embeddings", "--source-dir", str(tmp_path)]
    if profile is not None:
        args += ["--profile", profile]
    monkeypatch.setattr(sys, "argv", args)
    build = Mock()
    monkeypatch.setattr(builder, "build_embeddings", build)

    builder.main()

    context = profile == "context"
    build.assert_called_once_with(
        tmp_path,
        CONTEXT_TEXT_EMBEDDINGS_PATH if context else TEXT_EMBEDDINGS_PATH,
        templates=CONTEXT_PROMPT_TEMPLATES if context else PROMPT_TEMPLATES,
        bank_id=CONTEXT_BANK_ID if context else None,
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


def test_committed_container_bank_changes_only_four_material_descriptions():
    assert CONTAINER_DESCRIPTION_OVERRIDES == {
        "beverage_can": "an aluminum beverage can",
        "food_can": "a metal food can",
        "plastic_food_container": "a plastic food tub",
        "plastic_cup": "a disposable plastic cup",
    }
    primary = _read_embeddings(
        TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES, sha256=TEXT_EMBEDDINGS_SHA256
    )
    container = _read_embeddings(
        CONTAINER_TEXT_EMBEDDINGS_PATH,
        PROMPT_TEMPLATES,
        bank_id=CONTAINER_BANK_ID,
        sha256=CONTAINER_TEXT_EMBEDDINGS_SHA256,
        descriptions=CONTAINER_ITEM_DESCRIPTIONS,
    )
    assert container.shape == primary.shape == (len(ITEM_TYPES), 768)
    for index, item in enumerate(ITEM_TYPES):
        if item.key in CONTAINER_DESCRIPTION_OVERRIDES:
            assert not np.array_equal(container[index], primary[index])
        else:
            assert CONTAINER_ITEM_DESCRIPTIONS[index] == item.description
            np.testing.assert_array_equal(container[index], primary[index])


def test_container_builder_encodes_only_overrides_and_copies_verified_primary(
    monkeypatch, tmp_path
):
    primary = _read_embeddings(TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES)
    replacements = np.zeros((4, 768), dtype=np.float32)
    replacements[:, 0] = 1
    build = Mock(return_value=replacements)
    monkeypatch.setattr(builder, "_build_vectors", build)
    destination = tmp_path / "containers.npz"

    builder.build_container_embeddings(tmp_path, destination)

    build.assert_called_once_with(
        tmp_path,
        PROMPT_TEMPLATES,
        descriptions=list(CONTAINER_DESCRIPTION_OVERRIDES.values()),
    )
    actual = _read_embeddings(
        destination,
        PROMPT_TEMPLATES,
        bank_id=CONTAINER_BANK_ID,
        descriptions=CONTAINER_ITEM_DESCRIPTIONS,
    )
    for index, item in enumerate(ITEM_TYPES):
        expected = (
            replacements[0]
            if item.key in CONTAINER_DESCRIPTION_OVERRIDES
            else primary[index]
        )
        np.testing.assert_array_equal(actual[index], expected)


@pytest.mark.parametrize(
    "destination", [TEXT_EMBEDDINGS_PATH, CONTEXT_TEXT_EMBEDDINGS_PATH]
)
def test_container_builder_cannot_overwrite_existing_banks(tmp_path, destination):
    before = destination.read_bytes()
    with pytest.raises(ValueError, match="own output"):
        builder.build_container_embeddings(tmp_path, destination)
    assert destination.read_bytes() == before


def test_container_builder_refuses_changed_base_before_encoding(monkeypatch, tmp_path):
    primary = tmp_path / "primary.npz"
    primary.write_bytes(TEXT_EMBEDDINGS_PATH.read_bytes() + b"tampered")
    build = Mock()
    monkeypatch.setattr(builder, "_build_vectors", build)
    destination = tmp_path / "containers.npz"

    with pytest.raises(ValueError, match="Unverified"):
        builder.build_container_embeddings(tmp_path, destination, primary_path=primary)

    assert not destination.exists()
    build.assert_not_called()


def test_container_cli_uses_separate_builder_and_path(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_item_embeddings",
            "--source-dir",
            str(tmp_path),
            "--profile",
            "containers",
        ],
    )
    build = Mock()
    old_build = Mock()
    monkeypatch.setattr(builder, "build_container_embeddings", build)
    monkeypatch.setattr(builder, "build_embeddings", old_build)

    builder.main()

    build.assert_called_once_with(tmp_path, CONTAINER_TEXT_EMBEDDINGS_PATH)
    old_build.assert_not_called()


def test_tokenizer_uses_explicit_descriptions_without_changing_primary(
    monkeypatch, tmp_path
):
    tokenizer = Mock()
    tokenizer.encode_batch.side_effect = lambda prompts: [
        SimpleNamespace(ids=[index] * 64) for index, _ in enumerate(prompts)
    ]
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(
            Tokenizer=SimpleNamespace(from_file=Mock(return_value=tokenizer))
        ),
    )
    descriptions = list(CONTAINER_DESCRIPTION_OVERRIDES.values())

    tokens = builder._tokenize_prompts(tmp_path, descriptions=descriptions)

    tokenizer.encode_batch.assert_called_once_with(
        [
            template.format(value)
            for value in descriptions
            for template in PROMPT_TEMPLATES
        ]
    )
    assert tokens.shape == (8, 64)
    assert ITEM_TYPES[0].description == "a soda can"
