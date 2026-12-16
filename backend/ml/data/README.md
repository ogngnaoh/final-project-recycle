# Bundled text embeddings

These three small files are required runtime inputs for the SigLIP cross-check:

| File | Use |
| --- | --- |
| `item_text_embeddings.npz` | Primary material comparison |
| `material_context_embeddings.npz` | Context descriptions for restricted glass recovery and organic competitors |
| `organic_concept_embeddings.npz` | Five broad food/plant concepts appended to the unchanged context bank for uncertain organic recovery |

The primary and context banks contain normalized 768-dimensional vectors for the
same 27 internal visual descriptions in [`item_catalog.py`](../item_catalog.py).
The organic file contains five additional generic concepts: fruit, vegetable,
food, plant, and dried plant material. They map to the existing six frontend
categories or an unsupported competitor and do not add frontend choices.
No project images or model training are involved in building these text vectors.
All banks use the same encoder, so their evidence is correlated.

The runtime validates metadata, shapes and normalization. The context and organic
banks also require their exact SHA-256, pinned in `item_catalog.py`.
Verified primary SHA-256:
`6aaa6645b60b708b53d12dfa35b9e31aef75a869b88be73fdba9cce754250548`.
Verified context SHA-256:
`021f491c295ecec1e4137c8dc4ecb1886d0477001fb3dad0fa4be9badf63b3fd`.
Verified organic SHA-256:
`40052fdbeccb0e9b4c2e243b6e044922dad8da5bc70cf07c9d5c4c9bc507be8a`.

## Attribution

The model is Google's [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224),
converted by [ONNX Community](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX).
Sources are pinned to revision `dedd1e35000301332db9d8d769b3c0f9d5af72ad`.
The upstream [model card](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/blob/dedd1e35000301332db9d8d769b3c0f9d5af72ad/README.md)
identifies the model license as Apache 2.0. Preserve upstream attribution and
license notices when distributing model artifacts.

The image encoder download is 186,039,516 bytes; its hash and URL are pinned in
`item_catalog.py`. The display score uses the pinned SigLIP head constants
`sigmoid(112.66889953613281 * similarity - 16.771724700927734)`, extracted from
`/Exp_output_0` and `onnx::Add_3869` of `onnx/model_quantized.onnx` at that revision
(SHA-256 `87fb1dbb1c091ea083e71a6c6a92fb2a39dd360ef1415314d9d645ca2b22057d`).
That combined graph is not needed for serving. This score is not calibrated accuracy.

## Optional rebuild — not required for deployment

Use Python 3.12. Download the pinned
[text encoder](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/text_model_fp16.onnx)
and [tokenizer](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/tokenizer.json)
into a local directory as `text_model_fp16.onnx` and `tokenizer.json`.
`build_item_embeddings.py` checks their exact byte counts and hashes before use.
From `backend/`:

```sh
python -m pip install -r requirements-item-build.txt
python -m ml.build_item_embeddings --profile items --source-dir /path/to/sources --output /tmp/items.npz
python -m ml.build_item_embeddings --profile context --source-dir /path/to/sources --output /tmp/context.npz
python -m ml.build_item_embeddings --profile organic --source-dir /path/to/sources --output /tmp/organic.npz
```

The builder normalizes each template vector, averages per description, and
normalizes again. Compare vectors and metadata before changing bundled files;
small floating-point differences are possible across platforms. Changed auxiliary
artifacts need reviewed checksum updates. Keep the committed banks for deployment.
Serving needs neither the text encoder nor tokenizer; follow [ML setup](../../ML_README.md).
