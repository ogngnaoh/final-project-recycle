# Image classification

The backend uses the existing MobileNet waste classifier plus an optional local
SigLIP 2 cross-check. This is an inference improvement using pretrained models,
not model training. It keeps the six material categories and existing routes.
Recommendation storage, dashboards, Docker, and CI/CD remain separate team work.

## What the cross-check adds

- Checks a full image and an automatic 85% center view. Both must agree on the
  material and pass the existing similarity/margin gates before accepting it.
- Can confirm or correct a material, recover an uncertain prediction, or return
  `uncertain` when the evidence conflicts. Insufficient evidence normally retains
  the original result; unavailable optional weights always retain it.
- For uncertain results where both views favor glass, tries descriptions suited
  to handheld/close-up photos. Both checks still must pass the same gates. This
  uses the same SigLIP encoder, so it is correlated evidence, not a third model.
- Keeps detailed `item_type` evidence in the backend without adding frontend
  categories. The original prediction is preserved under `baseline`.

The baseline gates remain 0.70 top score / 0.15 margin; SigLIP gates remain
0.12 cosine similarity / 0.02 margin. These are heuristics, not accuracy guarantees.

## Install and run

Use **Python 3.12** (tested locally on macOS ARM64). From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
cd backend
python -m ml.download_model
python -m ml.download_items
python -m ml --require-refinement /absolute/path/to/item.jpg
python -m flask --app app run --port 5001
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.
For runtime-only installation, use `backend/requirements.txt` instead.
The original model is about **9 MB**; the optional SigLIP image encoder is about
**186 MB** (186,039,516 bytes). The first request includes model-load time;
SigLIP adds two image-encoder calls, or four when glass recovery is attempted.
It is not a live-video/frame-rate guarantee. Each worker loads its own models.

Downloads are explicit setup steps with size/SHA-256 verification and atomic
installation. Classification runs offline, uses ONNX Runtime, needs no API key,
and does not require Transformers, PyTorch, or the embedding-build dependencies.
The ML module does not save uploaded photos. Weights are ignored by Git.

Default files are `backend/models/waste-v1.onnx` and
`backend/models/item-siglip2-fp16.onnx`. Include both committed NPZ files under
`backend/ml/data/`; rebuilding text embeddings is not needed to run the app.
For an offline deployment, download weights during build/setup and include or
mount the verified artifacts. Never download weights inside an image request.
See [embedding provenance](ml/data/README.md) only if rebuilding those artifacts.

The backend loads `.env`; standalone CLI commands require exported environment
variables. Available settings are also listed in `.env.example`:

| Setting | Default / purpose |
|---|---|
| `ML_ITEM_REFINEMENT` | `auto`; `off` restores the original classifier response |
| `ML_GLASS_CONTEXT` | `on`; `off` disables only the extra glass recovery |
| `ML_MODEL_PATH` | Optional path to the same pinned MobileNet artifact |
| `ML_ITEM_MODEL_PATH` | Optional path to the same pinned SigLIP image artifact |

For a baseline-only run, skip `ml.download_items` and use:

```sh
ML_ITEM_REFINEMENT=off python -m ml /absolute/path/to/item.jpg
```

`--require-refinement` makes a CLI setup check fail if the cross-check is disabled
or unavailable, including a failed glass check when one is attempted. A normal
request falls back when the optional model is unavailable; inspect `decision`
when checking whether the second model actually ran. Missing/corrupt baseline
weights return an error. Move a corrupt artifact aside before downloading again.

## API and frontend handoff

```sh
curl -X POST http://127.0.0.1:5001/classify -F 'image=@/absolute/path/to/item.jpg'
```

`POST /classify` accepts multipart field `image` and does not need MongoDB.
`/health` checks MongoDB, not model readiness. The existing `/scan` route adds
recommendation/storage behavior and needs MongoDB and seeded recommendations.
Reuse one `ml.ImageClassifier()` per process when calling Python directly.

The six category keys stay **`metal`, `glass`, `paper`, `plastic_bottle`,
`plastic_other`, `organic`**. `uncertain` is a status, not another category.
Existing response fields remain `status`, `category`, `item`, `material`,
`confidence`, `reason`, `candidates`, and `model`. Cross-checking adds `baseline`,
`item_type`, `decision`, `refinement`, and score-source metadata.

**Score display needs care:** when `confidence_type` is `image_text_match`,
`confidence` is a transformed image/text similarity score, not a probability of
correct identification. Show `confidence_label` ("Model suggestion — confirm
material") instead of rendering that score as a percentage. Baseline confidence
is also a model score, not measured accuracy. Route and category compatibility
does not make the two scores interchangeable.
Use `status` for acceptance; do not apply the baseline's 0.70 threshold again
to a cross-check score in the frontend.

An uncertain result has `category: null`, `material: null`, and
`item: "Unknown item"`. Ask the user to retake or confirm a material; do not
silently turn the highest candidate into a confirmed recommendation. The current
frontend offers retake for uncertain results; material confirmation/correction
is follow-up frontend work. Recognizing a material alone does not establish
recycling eligibility, especially for composite packaging.

Errors use `{"error":{"code":"invalid_image","message":"..."}}`:

| HTTP | Code | Cause |
|---|---|---|
| 400 | `missing_image` | Missing multipart image or filename |
| 400 | `invalid_image` | Empty, corrupt, truncated, or non-image data |
| 413 | `image_too_large` | More than 8 MiB, 20 megapixels, or 9 MiB total request |
| 415 | `unsupported_image` | Not decoded JPEG/PNG/WebP, or animated image |
| 503 | `model_unavailable` | Baseline model missing/corrupt or inference failure |

Decoded content is checked independently of the filename/MIME type. Images are
EXIF-oriented and converted to RGB. Baseline preprocessing uses a 224×224 center
crop and the original model normalization; the cross-check uses its own input.

## Verification and limitations

From `backend/` with the virtual environment active:

```sh
python -m pytest tests --cov=ml --cov=app --cov-report=term-missing --cov-fail-under=80
python -m black --check ml
python -m pylint --persistent=n ml
python -m pip check
```

Unit tests use generated images and injected model outputs; they require neither
model downloads nor MongoDB. They check input validation, decision/fallback
behavior, API compatibility, and verified downloads. They are software checks,
not an accuracy benchmark. Run frontend tests separately with `python -m pytest
tests` from `frontend/`, because both test suites import a module named `app`.

Local checks include successful identifications and remaining uncertain cases.
Cross-device reliability has not been established. Lighting, backgrounds,
occlusion, small objects, and unfamiliar items can affect results, including
high-score mistakes. Before the demo, test the actual items through the team's
integrated camera flow on the presentation device. Keep manual confirmation.

## Model attribution

- [iAny waste v1](https://huggingface.co/sengtha/iany-waste-v1), MobileNetV2 by
  iAny / E-KHMER Technology, author-declared **CC BY 4.0**. Pinned revision:
  `dc47cfd41e0d50e86f866ea01cd02eca0f03115e`. The model author also credits
  TrashNet (Gary Thung and Mindy Yang, MIT), Drinking Waste Classification, and
  techsash/waste-classification-data; their source terms remain applicable.
- [SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224) by Google,
  [ONNX Community conversion](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX),
  **Apache-2.0**, pinned revision `dedd1e35000301332db9d8d769b3c0f9d5af72ad`.
  Model hashes are pinned in `ml/catalog.py` and `ml/item_catalog.py`.
  Preserve attribution and upstream license notices when distributing artifacts.
