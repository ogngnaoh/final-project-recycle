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
    CONTEXT_BANK_ID,
    CONTEXT_PROMPT_TEMPLATES,
    CONTEXT_TEXT_EMBEDDINGS_PATH,
    ITEM_MODEL_ID,
    ITEM_MODEL_REVISION,
    ITEM_TYPES,
    ORGANIC_BANK_ID,
    ORGANIC_CONCEPTS,
    ORGANIC_TEXT_EMBEDDINGS_PATH,
    PROMPT_TEMPLATES,
    TEXT_EMBEDDINGS_PATH,
    TEXT_MODEL_FILE,
    TEXT_MODEL_SHA256,
)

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
    source_dir: Path, templates=PROMPT_TEMPLATES, *, items=ITEM_TYPES
) -> np.ndarray:
    """Use the pinned tokenizer to encode the fixed item/template ordering."""
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel

    tokenizer = Tokenizer.from_file(str(source_dir / "tokenizer.json"))
    tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")
    tokenizer.enable_truncation(max_length=64)
    prompts = [
        template.format(item.description) for item in items for template in templates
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


def build_embeddings(
    source_dir: Path,
    output: Path,
    *,
    templates=PROMPT_TEMPLATES,
    bank_id=None,
    items=ITEM_TYPES,
) -> Path:
    """Encode each fixed description with one explicit, reproducible template bank."""
    # This import is deliberately optional outside the serving path.
    import onnxruntime as ort  # pylint: disable=import-outside-toplevel

    source_dir, output = Path(source_dir), Path(output)
    _verify_sources(source_dir)
    templates = tuple(templates)
    items = tuple(items)
    if not templates:
        raise ValueError("At least one prompt template is required.")
    tokens = _tokenize_prompts(source_dir, templates, items=items)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(source_dir / TEXT_MODEL_FILE),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    vectors = _encode_vectors(session, tokens, templates)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {} if bank_id is None else {"bank_id": np.asarray(bank_id)}
    np.savez_compressed(
        output,
        embeddings=vectors,
        keys=np.asarray([item.key for item in items]),
        descriptions=np.asarray([item.description for item in items]),
        templates=np.asarray(templates),
        revision=np.asarray(ITEM_MODEL_REVISION),
        source=np.asarray(ITEM_MODEL_ID),
        text_model_sha256=np.asarray(TEXT_MODEL_SHA256),
        **metadata,
    )
    return output


def main():
    """Rebuild the small committed artifact from explicitly downloaded sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile", choices=("items", "context", "organic"), default="items"
    )
    args = parser.parse_args()
    profiles = {
        "items": (TEXT_EMBEDDINGS_PATH, PROMPT_TEMPLATES, None, ITEM_TYPES),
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
    default_output, templates, bank_id, items = profiles[args.profile]
    result = build_embeddings(
        args.source_dir,
        args.output or default_output,
        templates=templates,
        bank_id=bank_id,
        items=items,
    )
    print(f"Built {args.profile} descriptions: {result}")


if __name__ == "__main__":
    main()
