# Image classification

The backend combines the existing MobileNet waste classifier with a local
SigLIP 2 cross-check in one classification pipeline. Both models are required.
This is an inference improvement using pretrained models, not model training.
It keeps the six material categories and existing routes.
Recommendation storage, dashboards, Docker, and CI/CD remain separate team work.

## What the cross-check adds

- Checks a full image and an automatic 85% center view. Both must agree on the
  material and pass the existing similarity/margin gates before accepting it.
- Can confirm or correct a material, recover an uncertain prediction, or return
  `uncertain` when the evidence conflicts. When cross-check evidence is weak,
  the joint decision can retain the baseline prediction after both models run.
- For uncertain results where both views favor glass, tries descriptions suited
  to handheld/close-up photos. Both checks still must pass the same gates. This
  uses the same SigLIP encoder, so it is correlated evidence, not a third model.
- For remaining uncertain results without a qualified competing material, checks
  five broad food/plant concepts against all context-bank competitors. Both views
  must pass the same gates for organic recovery. Accepted results and unsuccessful
  recovery outputs stay unchanged; recovery does not assert a specific item subtype.
- Keeps detailed `item_type` evidence in the backend without adding frontend
  categories. The original prediction is preserved under `baseline`.

The baseline gates remain 0.70 top score / 0.15 margin; SigLIP gates remain
0.12 cosine similarity / 0.02 margin. These are heuristics, not accuracy guarantees.

## Setup and run

Use **Python 3.12** (tested locally on macOS ARM64). From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
cd backend
python -m ml.download_model
python -m ml /absolute/path/to/item.jpg
python -m flask --app app run --port 5001
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.
For runtime-only installation, use `backend/requirements.txt` instead.
`python -m ml.download_model` verifies or downloads both required models.
The CLI check must succeed before treating the classifier as available in that
runtime. It runs the same integrated pipeline as the backend. Auxiliary embeddings
load when glass or organic recovery is attempted; an image that does not exercise
those paths does not verify their artifacts.

The baseline model is about **9 MB**; the SigLIP image encoder is about **186 MB**
(186,039,516 bytes). The first request includes model-load time;
SigLIP adds two image-encoder calls, plus two for each attempted recovery step
(up to six total). Organic recovery therefore adds latency to eligible uncertain results.
It is not a live-video/frame-rate guarantee. Each worker loads its own models.

Downloads are explicit setup steps with size/SHA-256 verification and atomic
installation. Classification runs offline, uses ONNX Runtime, needs no API key,
and does not require Transformers, PyTorch, or a tokenizer.
The ML module does not save uploaded photos. Weights are ignored by Git.

Default files are `backend/models/waste-v1.onnx` and
`backend/models/item-siglip2-fp16.onnx`. The upgrade also uses three committed NPZ
files under `backend/ml/data/`; rebuilding text embeddings is not needed.
For an offline deployment, download weights during build/setup and include or
mount the verified artifacts. Never download weights inside an image request.
The bundled text vectors are described under Model attribution below.

Model paths can be overridden as listed in `.env.example`. The backend loads
`.env`; standalone CLI commands require exported variables for these overrides:

| Setting | Default / purpose |
|---|---|
| `ML_MODEL_PATH` | Optional path to the same pinned MobileNet artifact |
| `ML_ITEM_MODEL_PATH` | Optional path to the same pinned SigLIP image artifact |

Missing/corrupt artifacts or inference failures encountered by the active path
cause the CLI check to fail and API requests to return `503 model_unavailable`.
Auxiliary artifacts and inference are checked when their recovery paths are attempted.
A weak-evidence decision
that retains the baseline prediction means both models ran successfully.
Inspect `decision` for the reason. Move a corrupt artifact aside before
downloading again.

## API and frontend handoff

```sh
curl -X POST http://127.0.0.1:5001/classify -F 'image=@/absolute/path/to/item.jpg'
```

`POST /classify` accepts multipart field `image` and does not need MongoDB.
`/health` checks MongoDB, not model readiness. The existing `/scan` route adds
recommendation/storage behavior and needs MongoDB and seeded recommendations.
With MongoDB configured, the existing `python seed.py` setup installs the six
recommendation records. Recommendation data and scan storage are unchanged here.
Reuse one `ml.ImageClassifier()` per process when calling Python directly.

The six category keys stay **`metal`, `glass`, `paper`, `plastic_bottle`,
`plastic_other`, `organic`**. `uncertain` is a status, not another category.
Existing response fields remain `status`, `category`, `item`, `material`,
`confidence`, `reason`, `candidates`, and `model`. Cross-checking adds `baseline`,
`item_type`, `decision`, `refinement`, and score-source metadata.

**Score display:** frontend code is unchanged and continues to display numeric
`confidence` (in `[0, 1]`) as a percentage. That value is a raw model score,
not measured accuracy or a calibrated probability. When `confidence_type` is
`image_text_match`, the score is a transformed image/text similarity. An accepted
refined result can have a low numeric score because its evidence gates differ
from the baseline's 0.70 threshold. Acceptance is represented by `status`.
Scores are not fabricated or rescaled to fit the existing percentage display.
The backend provides `confidence_type` and `confidence_label` metadata, which
the existing frontend does not use. No frontend changes are required for this PR.

An uncertain result has `category: null`, `material: null`, and
`item: "Unknown item"`. The existing frontend offers retake for uncertain results.
Do not silently turn the highest candidate into a confirmed recommendation.
Recognizing a material alone does not establish recycling eligibility,
especially for composite packaging.

Errors use `{"error":{"code":"invalid_image","message":"..."}}`:

| HTTP | Code | Cause |
|---|---|---|
| 400 | `missing_image` | Missing multipart image or filename |
| 400 | `invalid_image` | Empty, corrupt, truncated, or non-image data |
| 413 | `image_too_large` | More than 8 MiB, 20 megapixels, or 9 MiB total request |
| 415 | `unsupported_image` | Not decoded JPEG/PNG/WebP, or animated image |
| 503 | `model_unavailable` | Required artifact missing/corrupt or inference failure, including attempted glass or organic recovery |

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
model downloads nor MongoDB. They check input validation, joint decisions,
model failures, API compatibility, and verified downloads. They are software checks,
not an accuracy benchmark. Run frontend tests separately with `python -m pytest
tests` from `frontend/`, because both test suites import a module named `app`.

Local checks include successful identifications and remaining uncertain cases.
Cross-device reliability has not been established. Lighting, backgrounds,
occlusion, small objects, and unfamiliar items can affect results, including
high-score mistakes. Before the demo, test the actual items through the team's
integrated camera flow on the presentation device. Container deployment has not
been validated in this change; weight setup and the CLI runtime check are
still required on the deployment target.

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

The three bundled NPZ files contain normalized 768-dimensional text vectors:
27 primary descriptions, 27 context descriptions, and five supplemental organic
concepts (fruit, vegetable, food, plant, dried plant material). They were generated
from the pinned SigLIP text encoder using the descriptions/templates in
`ml/item_catalog.py`: normalize each template vector, average per description,
then normalize again. Context templates add handheld and close-up phrasing.
No project photos or model training were used. The inference encoder is shared,
so these checks provide correlated evidence. Rebuild tooling and experimental
reports are outside this runtime change; deployment uses the committed vectors.

| Artifact under `ml/data/` | SHA-256 |
|---|---|
| `item_text_embeddings.npz` | `6aaa6645b60b708b53d12dfa35b9e31aef75a869b88be73fdba9cce754250548` |
| `material_context_embeddings.npz` | `021f491c295ecec1e4137c8dc4ecb1886d0477001fb3dad0fa4be9badf63b3fd` |
| `organic_concept_embeddings.npz` | `40052fdbeccb0e9b4c2e243b6e044922dad8da5bc70cf07c9d5c4c9bc507be8a` |

The display-score constants in `ml/item_catalog.py` come from `/Exp_output_0`
and `onnx::Add_3869` in the same revision's `onnx/model_quantized.onnx`
(SHA-256 `87fb1dbb1c091ea083e71a6c6a92fb2a39dd360ef1415314d9d645ca2b22057d`).
That combined graph is not needed for serving; its score is not calibrated accuracy.
