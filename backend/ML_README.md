# Person 2: image classification

This module accepts a photo and suggests a broad item/material category using a
pretrained model. It includes preprocessing, local CPU inference, a Flask endpoint,
unit tests, and a command-line demo. It does not train a model or generate NYC
disposal rules. Person 3 owns recommendation lookup and statistics; Person 4 owns
container/CI/deployment integration.

The incremental [material classification extension](ITEM_REFINEMENT.md) now adds
optional category cross-checking while retaining this broad classifier as the
baseline and preserving its six category keys and broad display names. Fine-item
evidence requires no new frontend choices. A reliable `plastic_bag` subtype now
selects film-specific recommendations within `plastic_other`; reseed the database
with `python seed.py` when deploying this guidance update.
Paper/other-glass descriptors now retain their broad materials with conditional
guidance that distinguishes material identity from recycling eligibility.
Current policy `siglip_two_view_v4_contextual_glass` preserves that primary
decision and its original text bank. Only an `uncertain` result whose two primary
views both favor `glass` can use an auxiliary text bank to recover glass. All
27 descriptions compete using four templates; both auxiliary views must still
meet the original 0.12 similarity / 0.02 margin gates. Accepted primary results
and other primary categories are unchanged. Both banks use the same encoder,
so this is correlated evidence, not an independent model check; unchanged gate
values do not establish unchanged calibration. `ML_GLASS_CONTEXT=off` restores
v3 decision behavior while keeping the material cross-check enabled.
Run `python -m ml.download_items` from `backend/` to install the second model.
See that guide for the additive response fields, measured results and limitations.
The broad-only score/response examples on this page describe
`ML_ITEM_REFINEMENT=off`; the extension can correct the category and reports its
own score source while preserving the original response under `baseline`.

## Setup and demo

Use **Python 3.12** (tested on macOS ARM64). Run from the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
cd backend
python -m ml.download_model
python -m ml /absolute/path/to/item.jpg
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell instead.
For runtime-only installation, use `backend/requirements.txt`.
The first explicit download requires internet access; classification runs locally
without network or an API key. Uploaded photos are not saved by the ML module.

Weights default to `backend/models/waste-v1.onnx` regardless of the working
directory. `ML_MODEL_PATH` can select another local path **for the same pinned
artifact**. The backend loads `.env`; standalone CLI commands use exported
environment variables. Model paths/weights are not configurable through HTTP.
Weights are ignored by Git. The downloader verifies byte count and SHA-256,
installs atomically, and reuses an existing verified file. It refuses a corrupt
existing file; move that file aside and download again.

To test the HTTP interface, from `backend/` with the virtual environment active:

```sh
python -m flask --app app run --port 5001
```

In another terminal:

```sh
curl -X POST http://127.0.0.1:5001/classify -F 'image=@/absolute/path/to/item.jpg'
```

`/classify` does not query MongoDB. The existing `/health` endpoint does check
MongoDB and can return 503 when the database is absent. A successful health check
does not establish model readiness; install weights before starting the service.
The model is loaded once per worker on its first valid image, so the first request
includes load time. Each worker uses its own model and one ONNX intra-op CPU thread.
For the extension, include both committed text-bank NPZ files under `ml/data/`.
The context bank loads only for eligible glass abstentions and reuses the SigLIP
encoder session. The review command
`python -m ml --require-refinement /absolute/path/to/item.jpg` fails if an attempted
context inference is unavailable; it does not load that bank for an ineligible
image. See [embedding provenance and rebuild profiles](ml/data/README.md).

## Meeting walkthrough: 5–10 minutes

This section records the original broad-classifier demonstration. To reproduce
its original response shape after installing the extension, export
`ML_ITEM_REFINEMENT=off`; unset it to enable item refinement again.

This is the CLI and HTTP demonstration personally run by the project contributor
on 2026-12-14. The contributor shared terminal output confirming both CLI cases,
HTTP 200 for a valid upload, HTTP 400 for an invalid upload, and **108 passing
backend tests with 99.19% coverage**. This records those manual checks; it does not
claim a human code review or an independent model-accuracy evaluation.

Complete [Setup and demo](#setup-and-demo) first. The commands below use the
repository's `.venv` directly, so shell activation is not needed. They are for
macOS/Linux. On Windows, use `..\.venv\Scripts\python.exe` in place of
`../.venv/bin/python`, and `curl.exe` for the upload examples.

The sample images under `backend/evaluation/local/` and model weights under
`backend/models/` are **ignored by Git**. They exist on the original developer's
machine, but a teammate's fresh clone will not contain them. Run the model
downloader from the setup instructions and obtain the two sample images below
before trying to reproduce the exact outputs. Using a different photo can produce
a different classification or score.

<details>
<summary>Prepare the two demo images on a fresh clone (macOS/Linux)</summary>

From the repository root, enter `backend/`, download the pinned original TrashNet
archive and its license notice, then extract only the two named images:

```sh
cd backend
mkdir -p evaluation/local
curl -fL "https://raw.githubusercontent.com/garythung/trashnet/6fa2b878c6c1b4304b91109070ce0edf9279bb31/data/dataset-resized.zip" -o evaluation/local/trashnet.zip
curl -fL "https://raw.githubusercontent.com/garythung/trashnet/6fa2b878c6c1b4304b91109070ce0edf9279bb31/LICENSE" -o evaluation/local/TrashNet-LICENSE.txt
../.venv/bin/python - <<'PY'
import hashlib
from pathlib import Path
from zipfile import ZipFile

folder = Path("evaluation/local")
archive = folder / "trashnet.zip"
expected = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise SystemExit("Archive checksum mismatch; do not use this download.")
with ZipFile(archive) as images:
    for category in ("metal", "plastic"):
        name = f"{category}1.jpg"
        data = images.read(f"dataset-resized/{category}/{name}")
        (folder / name).write_bytes(data)
print("Ready: metal1.jpg and plastic1.jpg")
PY
```

On Windows, download the same archive and license, extract the two files manually,
and place `metal1.jpg` and `plastic1.jpg` in `backend/evaluation/local/`.
See [sample provenance and limitations](evaluation/README.md). These training-source
images are used to demonstrate integration, not measure accuracy on unseen photos.

</details>

### 1. Show a successful classification

Open Terminal A in the repository's `backend/` directory and run:

```sh
../.venv/bin/python -m ml evaluation/local/metal1.jpg
```

Show the image alongside the output. Expected fields: `status: "identified"`,
`category: "metal"`, `item: "Metal item"`, `material: "Metal"`, and `confidence`
approximately `0.9879`. The full output also contains ranked candidates and the
model revision. Small numeric differences across platforms are possible.

Explain: "The image is preprocessed and passed to the real pretrained model.
The model suggests metal. The confidence value is a model score, not measured
accuracy, and this model does not establish that the metal is aluminum."

### 2. Show an uncertain classification

In Terminal A:

```sh
../.venv/bin/python -m ml evaluation/local/plastic1.jpg
```

Expected fields: `status: "uncertain"`, `category: null`, `material: null`,
`item: "Unknown item"`, and `reason: "low_confidence"`. On the verified machine,
the top candidate was actually `glass`, with a score around `0.5042`, below the
0.70 threshold. It is not returned as a confirmed category.

Explain: "This example shows a model mistake caught by the score threshold.
The app should request another photo or manual confirmation before looking up
recycling instructions. The threshold does not catch every possible mistake."

### 3. Start the backend and call its HTTP interface

In Terminal A, start the local server:

```sh
../.venv/bin/python -m flask --app app run --port 5001
```

Wait for `Running on http://127.0.0.1:5001`. The Flask development-server warning
is expected for this local demo. **Leave Terminal A running.**

Open Terminal B and navigate to the same repository's `backend/` directory.
For example, replace `/path/to/final-project-recycle` below with your checkout's
actual location:

```sh
cd "/path/to/final-project-recycle/backend"
curl -i http://127.0.0.1:5001/classify -F "image=@evaluation/local/metal1.jpg"
```

Expected: `HTTP/1.1 200 OK`, JSON content type, `status: "identified"`, and
`category: "metal"`. This demonstrates the image-upload contract Person 3 can
call. MongoDB is not needed for this endpoint. Visiting the URL in a browser
performs a GET and is not the same as sending this multipart POST.

### 4. Show invalid-file handling

In Terminal B, deliberately upload the repository's text README:

```sh
curl -i http://127.0.0.1:5001/classify -F "image=@../README.md"
```

Expected: `HTTP/1.1 400 BAD REQUEST` with:

```json
{"error":{"code":"invalid_image","message":"The uploaded file is not a valid image."}}
```

Explain: "Invalid input receives a controlled error instead of being classified."

### 5. Run the tests and stop the server

In Terminal B, still in `backend/`:

```sh
../.venv/bin/python -m pytest tests --cov=ml --cov=app --cov-report=term-missing --cov-fail-under=80
```

The original verification reported **108 passed** and **99.19% statement
coverage**, above the required 80%. Current totals are in the
[extension verification](ITEM_REFINEMENT.md#verification).
This is code coverage, not model accuracy.
Save the terminal output as evidence of your own run. Finally, return to
Terminal A and press **Control + C** to stop the server.

For an additional personal-photo check, use a JPEG, PNG, or WebP image:

```sh
../.venv/bin/python -m ml "/absolute/path/to/your-photo.jpg"
```

Record incorrect and uncertain results as well as correct ones. The existing
frontend still uses mock results; this walkthrough demonstrates the implemented
ML module and backend API. Team integration is described below.

## Contract for Person 3

Use `POST /classify` with multipart field `image`, or reuse one classifier in the
backend process:

```python
from ml import ImageClassifier

classifier = ImageClassifier()  # create once, not on every request
result = classifier.classify(image_bytes)
if result["status"] == "identified":
    category = result["category"]  # stable key for MongoDB lookup
```

Example successful response (illustrative values):

```json
{
  "status": "identified",
  "category": "metal",
  "item": "Metal item",
  "material": "Metal",
  "confidence": 0.88,
  "reason": null,
  "candidates": [
    {"label": "can", "score": 0.88},
    {"label": "glass", "score": 0.06},
    {"label": "plastic_bottle", "score": 0.03}
  ],
  "model": {
    "id": "sengtha/iany-waste-v1",
    "revision": "dc47cfd41e0d50e86f866ea01cd02eca0f03115e"
  }
}
```

Candidate labels are raw model labels in descending score order. Only the top
three are included; their scores need not sum to one. `confidence` is the top
softmax score, **not a measured accuracy or calibrated probability of correctness**.

| Raw model label | MongoDB category | Display item | Material |
|---|---|---|---|
| `can` | `metal` | Metal item | Metal |
| `glass` | `glass` | Glass item | Glass |
| `organic` | `organic` | Organic material | Organic |
| `other` | null | Unknown item | null |
| `paper` | `paper` | Paper or cardboard | Paper |
| `plastic_bottle` | `plastic_bottle` | Plastic bottle | Plastic |
| `plastic_other` | `plastic_other` | Other plastic item | Plastic |

Inference returns HTTP 200 with `status: "uncertain"` when the top class is `other`,
the top score is below 0.70, or its lead over the second score is below 0.15.
`category` and `material` are then null and `item` is `"Unknown item"`.
`reason` is respectively `unsupported_item`, `low_confidence`, or
`ambiguous_prediction`. The score/candidates remain available for inspection.
These thresholds are initial heuristics; validate them with independent photos
before changing them. They do not reliably detect every unfamiliar object.

For uncertain results, request another photo or manual category confirmation.
Do not silently use the first candidate as a confirmed recommendation key.
For identified results, the existing `/scan` route fetches curated guidance and
two craft ideas, adding `disposal` and `crafts` fields. Material alone cannot
establish whether an item meets NYC recycling rules. For example, `glass` does
not distinguish bottles from other glass objects, and `plastic_other` does not
identify a resin or whether an object is rigid.

**The frontend in this branch's base checkout still returns mock results.**
The inspected `feature/full-integration` branch at `27a30f0` already calls
`/classify` and includes uncertainty handling and material confirmation. It still
needs recommendation retrieval based on the user's confirmed material. Its
confirmation flow should not be bypassed by automatically saving the raw model
prediction. See the [review and integration guide](ML_REVIEW.md) for the current
handoff, score-display requirement, and reproducible checks.

Errors have this shape:

```json
{"error": {"code": "invalid_image", "message": "The uploaded file is not a valid image."}}
```

| HTTP status | Code | Meaning |
|---|---|---|
| 400 | `missing_image` | Missing multipart file or empty filename |
| 400 | `invalid_image` | Empty, corrupt, truncated, or non-image data |
| 413 | `image_too_large` | More than 8 MiB, 20 megapixels, or 9 MiB total request |
| 415 | `unsupported_image` | Decoded format other than JPEG/PNG/WebP, or animation |
| 503 | `model_unavailable` | Missing/corrupt weights or failed/invalid inference |

The actual decoded format is checked; a filename or MIME type is not trusted.
Images are EXIF-oriented, composited on white if transparent, converted to RGB,
center-cropped to a square and resized to 224×224 with Pillow bilinear sampling.
Input is contiguous float32 NHWC `[1, 224, 224, 3]`, scaled by `x / 127.5 - 1`.
The model already outputs softmax probabilities; no second softmax is applied.

## Model provenance and scope

- Model: [iAny waste v1](https://huggingface.co/sengtha/iany-waste-v1), MobileNetV2.
- Author: iAny / E-KHMER Technology. Author-declared model license: **CC BY 4.0**.
- Immutable revision: `dc47cfd41e0d50e86f866ea01cd02eca0f03115e`.
- Artifact: `model.onnx`, 8,957,776 bytes.
- SHA-256: `67821bc4aa7e65f57d0e6db405dcc28ef7994370ef934284c227ce5095ffc4ca`.
- [Pinned model card and attribution](https://huggingface.co/sengtha/iany-waste-v1/blob/dc47cfd41e0d50e86f866ea01cd02eca0f03115e/README.md).
- [Author's training recipe](https://github.com/sengtha/iAny/blob/main/docs/WASTE-MODEL.md)
  and [preprocessing implementation](https://github.com/sengtha/iAny/blob/main/src/lib/wasteOnnx.ts).
- Runtime: [ONNX Runtime Python](https://onnxruntime.ai/docs/get-started/with-python.html).

Attribution also belongs to [TrashNet by Gary Thung and Mindy Yang](https://github.com/garythung/trashnet)
(MIT), Drinking Waste Classification, and techsash/waste-classification-data,
as listed by the model author. The model card notes that source datasets retain
their own terms; this module downloads weights rather than redistributing datasets.
Preserve this attribution in distributed documentation.

The upstream training merges metal into `can` and cardboard into `paper`.
The original model therefore cannot identify these subtypes on its own. The
optional second stage can suggest specific item names, but still cannot establish
aluminum versus steel. This remains an educational prototype,
not a general object detector. Use one centered item in good lighting. Multiple
items, contamination, small objects, electronics, and unfamiliar images may be
misclassified, sometimes with high scores. There is no independent NYC-photo
accuracy measurement yet. See [the recorded smoke check and additional small
evaluation](evaluation/README.md).

## Verification

Verified locally on 2026-12-14 UTC: **108 backend tests passed**, with **99.19%
statement coverage** across `ml` and `app`; all four existing frontend tests
passed in their separate process. Black passed, ML Pylint scored 10.00/10, and
`pip check` found no broken requirements. The actual backend `/classify` also
returned HTTP 200 / `metal` for the real `metal1.jpg` fixture using pinned weights,
and HTTP 400 for invalid bytes. These checks measure software behavior, not model
accuracy on new photos.

From `backend/` with the virtual environment active:

```sh
python -m pytest tests --cov=ml --cov=app --cov-report=term-missing --cov-fail-under=80
python -m black --check ml app.py tests/test_classification_api.py tests/test_ml_core.py tests/test_ml_model.py
python -m pylint --persistent=n ml
python -m pip check
```

Unit tests use generated image files and injected predictions/sessions. They
require neither model downloads nor a running MongoDB. They verify decoding,
orientation, numeric inputs, label order, abstention, output validation, upload
limits, errors, model caching/concurrency, and verified downloads.

Run frontend regressions in a **separate process**, from `frontend/`:

```sh
python -m pytest tests
```

Both existing test suites import a module named `app`; collecting them together
in one pytest process can collide. The root pytest configuration also points to
a nonexistent root `tests` folder, so use the explicit subsystem commands above.

Before a demo, repeat the real-image CLI/API examples. Before claiming an accuracy
number, collect new photos with known labels, cover every supported category and
out-of-scope objects, separate any threshold-tuning images from final evaluation,
and report wrong predictions and abstentions as well as correct predictions.

## Deployment handoff for Person 4

Use a Python 3.12 backend image, install `requirements.txt`, and run
`python -m ml.download_model` from the backend directory during image build or a
controlled initialization step. Include the weights in the final image or mount
the verified artifact at `ML_MODEL_PATH`. Do not make request handling download
weights. Run offline unit tests with the coverage command above in the backend
workflow. `gunicorn --bind 0.0.0.0:5001 app:app` starts the Linux backend service.
The frontend container does not need ML dependencies. Dockerfiles, workflows,
credentials, and DigitalOcean deployment remain Person 4's team responsibility.
