# Item description embeddings

All three bundled NPZ files contain one normalized 768-dimensional float32 text vector
for each of the same **27** entries in `ml.item_catalog.ITEM_TYPES`: 16 supported
item types and 11 negative competitors, including unsupported `beverage_carton`.
They share the pinned text encoder and catalog keys. The original and context
banks share descriptions with different templates; the optional container bank
changes four descriptions while retaining the original two templates:

| Artifact | Templates applied to every catalog entry | Purpose |
|---|---|---|
| `item_text_embeddings.npz` | `this is a photo of {}.`; `a photo of {}.` | Original primary bank, unchanged by v4 |
| `material_context_embeddings.npz` | Both primary templates; `a person holding {}.`; `a close-up photo of {}.` | Optional v4 glass-context recovery |
| `container_text_embeddings.npz` | Both primary templates; four material-explicit descriptions | Container experiment, disabled by default |

The auxiliary bank does not replace the primary bank or remove negative
competitors. It is attempted only after an uncertain primary result whose two
views both choose glass. Both auxiliary views must also choose glass and meet
the original 0.12 similarity / 0.02 margin gates. It uses the same image encoder
session, so this is correlated evidence; unchanged numerical gates do not
establish unchanged calibration. `ML_GLASS_CONTEXT=off` retains v3 decision
behavior. See the [policy and API contract](../../ITEM_REFINEMENT.md).

The film and common-material mapping updates retained the original vectors:
`plastic_bag` maps to `plastic_other`, `other_paper` to `paper`, and `other_glass`
to `glass`. Those mapping changes require no embedding rebuild. To build the primary or context
bank, the project encodes each fixed description with every selected template,
normalizes each template vector, averages them, and normalizes the resulting
item vector. No project photos are used in this build; it does not train the model.

Each NPZ records ordered keys, descriptions, templates, model revision, source
model ID, and `text_model_sha256`. The runtime checks the keys, descriptions,
templates, revision, matching text-model checksum, array dimensions, finite
values, and unit norms before using the vectors. The context artifact additionally
records `bank_id: siglip_handheld_closeup_v1`, and the loader checks that ID and
the exact NPZ file SHA-256 against `CONTEXT_BANK_ID` and
`CONTEXT_TEXT_EMBEDDINGS_SHA256` in [`ml/item_catalog.py`](../item_catalog.py).
The committed context artifact's SHA-256 is
`021f491c295ecec1e4137c8dc4ecb1886d0477001fb3dad0fa4be9badf63b3fd`.
Rebuild when descriptions or templates change; do not edit metadata to disguise
stale vectors. A changed context artifact requires a reviewed checksum update.

## Attribution and pinned sources

The pretrained model is Google's
[SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224), described by
[Tschannen et al. (2025)](https://arxiv.org/abs/2502.14786). The FP16 ONNX
conversion comes from
[ONNX Community](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX).
Both repositories identify the model license as
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

All conversion artifacts used here are pinned to revision
`dedd1e35000301332db9d8d769b3c0f9d5af72ad` of
`onnx-community/siglip2-base-patch16-224-ONNX`; see its
[pinned model card](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/blob/dedd1e35000301332db9d8d769b3c0f9d5af72ad/README.md).
The project-specific derivative is the embedding table generated from the
descriptions and templates in `ml/item_catalog.py` by
`ml/build_item_embeddings.py`. Preserve this source attribution and the upstream
license notices when distributing model artifacts.

The rebuild verifies these **two** source artifacts by byte count and SHA-256:

| Local source filename | Exact source URL | Bytes | SHA-256 |
|---|---|---:|---|
| `text_model_fp16.onnx` | [Pinned FP16 text encoder](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/text_model_fp16.onnx) | 564,862,230 | `711da56ada0a4aa11c7dd3320df741081a3cae4f0ae1b5e5c6d5b294738d0eb0` |
| `tokenizer.json` | [Pinned tokenizer](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/tokenizer.json) | 34,363,039 | `cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322` |

## Reproduce the artifacts

Use the project's Python 3.12 virtual environment. From the repository root,
enter `backend/`, install the optional build dependencies, and download the two
sources into an ignored local directory:

```sh
cd backend
python -m pip install -r requirements-item-build.txt
mkdir -p evaluation/local/item-embedding-build
curl -fL "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/text_model_fp16.onnx" -o evaluation/local/item-embedding-build/text_model_fp16.onnx
curl -fL "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/tokenizer.json" -o evaluation/local/item-embedding-build/tokenizer.json
python -m ml.build_item_embeddings --profile items --source-dir evaluation/local/item-embedding-build
python -m ml.build_item_embeddings --profile context --source-dir evaluation/local/item-embedding-build
```

Both commands verify the same two source artifacts before encoding. The `items`
profile is the default and writes `ml/data/item_text_embeddings.npz`; `context`
uses the four templates, records its bank ID, and writes
`ml/data/material_context_embeddings.npz` without changing the primary bank.
To compare rebuilds without replacing committed artifacts, use explicit outputs:

```sh
python -m ml.build_item_embeddings --profile items --source-dir evaluation/local/item-embedding-build --output evaluation/local/rebuilt-item-text.npz
python -m ml.build_item_embeddings --profile context --source-dir evaluation/local/item-embedding-build --output evaluation/local/rebuilt-context-text.npz
```

Compare the stored arrays and metadata, allowing small floating-point differences
across runtime versions or hardware. An NPZ container's file hash alone does not
establish vector equivalence, but serving deliberately requires the reviewed
context artifact's exact hash. Do not replace the pinned checksum merely to make
an unreviewed rebuild load.

Serving the refinement stage needs only the committed NPZ files, the pinned FP16
image encoder installed with `python -m ml.download_items`, and the normal
`requirements.txt` dependencies. The text encoder, tokenizer, and optional
`requirements-item-build.txt` packages are build tools. Serving does not require
PyTorch, Transformers, or tokenizers and never downloads or rebuilds embeddings
during an image request. The existing broad MobileNet classifier continues to use
its own model artifact.
The context bank loads lazily only for eligible glass abstentions. If that
attempt fails verification or inference, ordinary requests retain the primary
result with context-unavailable diagnostics; `python -m ml --require-refinement`
reports an error for that attempted failure. The strict flag does not force an
ineligible image to load the context bank.

## Image encoder and score-head provenance

The serving image encoder is
[`onnx/vision_model_fp16.onnx`](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/vision_model_fp16.onnx),
186,039,516 bytes, SHA-256
`a1959f7bd3993a607e48839f6d01e25b876fe76afda301b028b78eef68aabd95`.
Its default local path is `backend/models/item-siglip2-fp16.onnx`.

For accepted SigLIP decisions, the numeric score is
`sigmoid(112.66889953613281 * cosine_similarity - 16.771724700927734)`.
The scale and bias were extracted from `/Exp_output_0` and `onnx::Add_3869` in
[`onnx/model_quantized.onnx`](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/model_quantized.onnx)
at the same pinned revision: 378,000,135 bytes, SHA-256
`87fb1dbb1c091ea083e71a6c6a92fb2a39dd360ef1415314d9d645ca2b22057d`.
That combined graph is provenance for the constants, **not a serving dependency**
or an embedding-build input. The sigmoid value is an image/text match score, not
measured accuracy or calibrated recycling probability; use the API's
`confidence_label` for the confirmation UI.
The score uses the lower category similarity across the two accepted views. For
a context recovery, this similarity and the candidate scores come from the
auxiliary bank, and response metadata records its ID, templates, and checksum
alongside the preserved primary decision.

## Optional material-explicit container profile

`container_text_embeddings.npz` is **off by default**, enabled only by
`ML_CONTAINER_PROMPTS=on` or an explicit predictor argument. Bank ID:
`siglip_material_explicit_containers_v1`; SHA-256:
`bc1c27786eb51b4d2a703d8885957721617469aa51c98854b6a34ec12ac749fc`.

It replaces four rows with two-template averages: `an aluminum beverage can`,
`a metal food can`, `a plastic food tub`, and `a disposable plastic cup`.
All other 23 rows are copied exactly from the pinned original bank, whose checksum
is saved in the new artifact. It adds no candidate labels or encoder calls. Loading
validates its checksum, bank identity, descriptions, templates, base-bank identity,
encoder revision and normalized shape; failure is reported as unavailable.

Rebuild from the same verified sources, without replacing the original/context files:

```sh
python -m ml.build_item_embeddings --profile containers --source-dir /absolute/path/to/verified-siglip2-sources
```

The candidate's new independent comparison did not show additional material gains,
so it remains experimental and disabled by default. See the
[validation record](../../evaluation/container-validation-outcome.json).

## Optional broad organic profile

`organic_text_embeddings.npz` is **off by default**, enabled only by
`ML_ORGANIC_PROMPTS=on` or an explicit predictor argument. Bank ID:
`siglip_broad_organic_v1`; SHA-256:
`c5985e9452a8c5400e072a6c4b76a8a27a3a27ffe168de184c7e9d659df57ef0`.

It replaces only `food_scraps` with the two-template average for
`food, including whole fruit or vegetables, leftovers and food scraps`.
Each text embedding is normalized, averaged, and renormalized into one vector.
The other 26 vectors, including the leaf and all unsupported descriptions, are
copied exactly from the original bank. There are still 27 competing entries;
this does not add frontend classes or extra encoder calls. Model weights, gates
and glass-context logic are unchanged. Loading verifies the artifact hash,
description metadata, base-bank hash, source revision, shape and normalization.

```sh
python -m ml.build_item_embeddings --profile organic --source-dir /absolute/path/to/verified-siglip2-sources
```

This profile cannot be enabled together with the independent container profile;
the runtime raises a configuration error rather than choosing a hidden priority.
The builder protects original, context and container output files. The new bank
exactly matches the frozen single-description development candidate. It did not
gain correct organic acceptances in the development regression, so it remains an
experimental comparison rather than an enabled improvement. See the
[organic evaluation](../../evaluation/README.md#organic-description-experiment-default-off).
