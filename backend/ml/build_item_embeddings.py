"""Rebuild fixed text embeddings; optional tooling, never run during a request.

Install requirements-item-build.txt, then provide --source-dir containing the
two pinned source artifacts listed below. Only the generated small NPZ and the
image encoder are used by the application, so it needs no tokenizer or PyTorch.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .item_catalog import (
    CONTAINER_BANK_ID,
    CONTAINER_DESCRIPTION_OVERRIDES,
    CONTAINER_ITEM_DESCRIPTIONS,
    CONTAINER_TEXT_EMBEDDINGS_PATH,
    CONTEXT_BANK_ID,
    CONTEXT_PROMPT_TEMPLATES,
    CONTEXT_TEXT_EMBEDDINGS_PATH,
    ITEM_MODEL_ID,
    ITEM_MODEL_REVISION,
    ITEM_TYPES,
    ORGANIC_BANK_ID,
    ORGANIC_FOOD_DESCRIPTION,
    ORGANIC_ITEM_DESCRIPTIONS,
    ORGANIC_TEXT_EMBEDDINGS_PATH,
    PROMPT_TEMPLATES,
    TEXT_EMBEDDINGS_PATH,
    TEXT_EMBEDDINGS_SHA256,
    TEXT_MODEL_FILE,
    TEXT_MODEL_SHA256,
)
from .item_model import _read_embeddings

SOURCE_FILES = {
    TEXT_MODEL_FILE: (
        564_862_230,
        TEXT_MODEL_SHA256,
    ),
    "tokenizer.json": (
        34_363_039,
        "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    ),
}


def _verify_sources(source_dir: Path) -> None:
    """Reject changed text-model or tokenizer bytes before encoding prompts."""
    for name, (size, sha256) in SOURCE_FILES.items():
        path = source_dir / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != size or digest != sha256:
            raise ValueError(f"Unverified source artifact: {name}")


def _tokenize_prompts(
    source_dir: Path, templates=PROMPT_TEMPLATES, *, descriptions=None
) -> np.ndarray:
    """Use the pinned tokenizer to encode the fixed item/template ordering."""
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel

    tokenizer = Tokenizer.from_file(str(source_dir / "tokenizer.json"))
    tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")
    tokenizer.enable_truncation(max_length=64)
    descriptions = (
        [item.description for item in ITEM_TYPES]
        if descriptions is None
        else descriptions
    )
    prompts = [
        template.format(value) for value in descriptions for template in templates
    ]
    return np.asarray(
        [encoding.ids for encoding in tokenizer.encode_batch(prompts)], dtype=np.int64
    )


def _encode_vectors(
    session, tokens: np.ndarray, templates=PROMPT_TEMPLATES
) -> np.ndarray:
    """Average normalized template embeddings into one unit vector per item."""
    # Batch by item to bound memory during a reproducible development rebuild.
    vectors = []
    for start in range(0, len(tokens), len(templates)):
        encoded = np.asarray(
            session.run(
                ["pooler_output"],
                {"input_ids": tokens[start : start + len(templates)]},
            )[0],
            dtype=np.float32,
        )
        if encoded.shape != (len(templates), 768) or not np.all(np.isfinite(encoded)):
            raise ValueError("Unexpected text model output.")
        norms = np.linalg.norm(encoded, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("Empty text embedding.")
        mean = (encoded / norms).mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm <= 0:
            raise ValueError("Empty averaged text embedding.")
        vectors.append(mean / norm)
    return np.asarray(vectors, dtype=np.float32)


def _build_vectors(source_dir, templates, *, descriptions=None):
    """Encode only the requested descriptions using verified offline sources."""
    # This import is deliberately optional outside the serving path.
    import onnxruntime as ort  # pylint: disable=import-outside-toplevel

    _verify_sources(source_dir)
    tokens = (
        _tokenize_prompts(source_dir, templates)
        if descriptions is None
        else _tokenize_prompts(source_dir, templates, descriptions=descriptions)
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(source_dir / TEXT_MODEL_FILE),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return _encode_vectors(session, tokens, templates)


def _write_bank(output, vectors, templates, descriptions, metadata):
    """Write a complete bank with exact description and encoder provenance."""
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        embeddings=vectors,
        keys=np.asarray([item.key for item in ITEM_TYPES]),
        descriptions=np.asarray(descriptions),
        templates=np.asarray(templates),
        revision=np.asarray(ITEM_MODEL_REVISION),
        source=np.asarray(ITEM_MODEL_ID),
        text_model_sha256=np.asarray(TEXT_MODEL_SHA256),
        **metadata,
    )
    return output


def build_embeddings(
    source_dir: Path, output: Path, *, templates=PROMPT_TEMPLATES, bank_id=None
) -> Path:
    """Encode each fixed description with one explicit, reproducible template bank."""
    templates = tuple(templates)
    if not templates:
        raise ValueError("At least one prompt template is required.")
    vectors = _build_vectors(Path(source_dir), templates)
    return _write_bank(
        Path(output),
        vectors,
        templates,
        [item.description for item in ITEM_TYPES],
        {} if bank_id is None else {"bank_id": np.asarray(bank_id)},
    )


def _copy_primary_vectors(output, primary_path, protected_paths):
    """Verify the source and prevent an optional profile overwriting another bank."""
    primary_path = Path(primary_path)
    if output.resolve() in {
        primary_path.resolve(),
        *(path.resolve() for path in protected_paths),
    }:
        raise ValueError("Prompt profile requires its own output artifact.")
    return _read_embeddings(
        primary_path, PROMPT_TEMPLATES, sha256=TEXT_EMBEDDINGS_SHA256
    ).copy()


def build_container_embeddings(
    source_dir: Path, output: Path, *, primary_path=TEXT_EMBEDDINGS_PATH
) -> Path:
    """Replace four rows while preserving every other pinned primary vector."""
    output = Path(output)
    vectors = _copy_primary_vectors(
        output,
        primary_path,
        (
            TEXT_EMBEDDINGS_PATH,
            CONTEXT_TEXT_EMBEDDINGS_PATH,
            ORGANIC_TEXT_EMBEDDINGS_PATH,
        ),
    )
    indices = [
        index
        for index, item in enumerate(ITEM_TYPES)
        if item.key in CONTAINER_DESCRIPTION_OVERRIDES
    ]
    descriptions = [CONTAINER_ITEM_DESCRIPTIONS[index] for index in indices]
    vectors[indices] = _build_vectors(
        Path(source_dir), PROMPT_TEMPLATES, descriptions=descriptions
    )
    return _write_bank(
        output,
        vectors,
        PROMPT_TEMPLATES,
        CONTAINER_ITEM_DESCRIPTIONS,
        {
            "bank_id": np.asarray(CONTAINER_BANK_ID),
            "base_embeddings_sha256": np.asarray(TEXT_EMBEDDINGS_SHA256),
        },
    )


def build_organic_embeddings(
    source_dir: Path, output: Path, *, primary_path=TEXT_EMBEDDINGS_PATH
) -> Path:
    """Broaden the food row; copy all other rows from the exact original bank."""
    output = Path(output)
    vectors = _copy_primary_vectors(
        output,
        primary_path,
        (
            TEXT_EMBEDDINGS_PATH,
            CONTEXT_TEXT_EMBEDDINGS_PATH,
            CONTAINER_TEXT_EMBEDDINGS_PATH,
        ),
    )
    index = next(
        index for index, item in enumerate(ITEM_TYPES) if item.key == "food_scraps"
    )
    vectors[index] = _build_vectors(
        Path(source_dir), PROMPT_TEMPLATES, descriptions=[ORGANIC_FOOD_DESCRIPTION]
    )[0]
    return _write_bank(
        output,
        vectors,
        PROMPT_TEMPLATES,
        ORGANIC_ITEM_DESCRIPTIONS,
        {
            "bank_id": np.asarray(ORGANIC_BANK_ID),
            "base_embeddings_sha256": np.asarray(TEXT_EMBEDDINGS_SHA256),
        },
    )


def main():
    """Rebuild the small committed artifact from explicitly downloaded sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile",
        choices=("items", "context", "containers", "organic"),
        default="items",
    )
    args = parser.parse_args()
    if args.profile == "containers":
        result = build_container_embeddings(
            args.source_dir, args.output or CONTAINER_TEXT_EMBEDDINGS_PATH
        )
        print(f"Built {args.profile} descriptions: {result}")
        return
    if args.profile == "organic":
        result = build_organic_embeddings(
            args.source_dir, args.output or ORGANIC_TEXT_EMBEDDINGS_PATH
        )
        print(f"Built {args.profile} descriptions: {result}")
        return
    context = args.profile == "context"
    output = args.output or (
        CONTEXT_TEXT_EMBEDDINGS_PATH if context else TEXT_EMBEDDINGS_PATH
    )
    result = build_embeddings(
        args.source_dir,
        output,
        templates=CONTEXT_PROMPT_TEMPLATES if context else PROMPT_TEMPLATES,
        bank_id=CONTEXT_BANK_ID if context else None,
    )
    print(f"Built {args.profile} descriptions: {result}")


if __name__ == "__main__":
    main()
