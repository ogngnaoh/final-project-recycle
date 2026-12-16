# Incremental material classification (Person 2)

The proposal asks users to photograph an item, then see NYC disposal guidance
and two craft ideas. The original classifier supplies broad material categories.
The extension adds a local category cross-check that can confirm, correct, or
recover the material prediction. Current v4 retains the v3 primary policy and
adds a restricted context-bank recovery for uncertain glass candidates.
The current scope prioritizes accuracy on the existing
six broad categories; top-level item names use the original broad labels.
Specific item evidence remains optional metadata for the backend to specialize
guidance, without adding a frontend category. The original classifier and its weights
remain available as the baseline.

For teammate review, start with the [reproduction and integration checklist](ML_REVIEW.md).

Current measured change: glass acceptance increased from **2 / 6 to 4 / 6**
on the already-seen webcam development frames. The new 35-photo public holdout
retained **21 correct / 0 incorrect / 14 uncertain** outcomes and did not produce
any auxiliary recoveries; it shows no observed regression, not independent
confirmation of the webcam gain. Two glass webcam frames remain unresolved.
The current backend verification is **536 passing tests, 97.23% coverage**.
See the [glass evaluation](evaluation/README.md#contextual-glass-recovery-current-v4)
for full denominators, provenance and limitations.

## What changed

```text
Existing upload validation → existing iAny material classifier
                               ↓ baseline preserved
              SigLIP 2: full image + automatic 85% center crop
                               ↓ category agreement and score gates
          Confirm/correct/recover category, or abstain on disagreement
                               ↓ only uncertain + both primary views favor glass
          Optional context bank: recover glass only if both views pass gates
                               ↓
          Existing MongoDB recommendation lookup through /scan
```

The original preprocessing, six category keys, **0.70 confidence / 0.15 margin**
baseline gates, `/classify`, and `/scan` routes remain in place. The default
`CategoryAdjudicator` evaluates both identified and uncertain baseline results.
In each view, it takes the maximum similarity among item descriptions belonging
to each category, then compares the six category scores and unsupported-object
competitors. Both views must choose the same supported category with cosine
similarity at least **0.12** and category margin at least **0.02**. A close
bottle-versus-jar result therefore need not prevent a supported `glass` decision.
A diagnostic subtype additionally requires agreement and a subtype margin in
both views. Subtype ambiguity does not block an otherwise supported broad result.
Conflicting evidence can change a result to `uncertain`; weak evidence may retain
the baseline, subject to the expanded-material guard below. An unavailable
primary optional model preserves the baseline. These experimental gates are not
calibrated accuracy guarantees.

| Existing category | New candidate item types |
|---|---|
| `metal` | `beverage_can`, `food_can` |
| `glass` | `glass_bottle`, `glass_jar`, `other_glass` |
| `paper` | `paper_sheet`, `newspaper`, `cardboard_box`, `cardboard_tube`, `other_paper` |
| `plastic_bottle` | `plastic_bottle` |
| `plastic_other` | `plastic_food_container`, `plastic_cup`, `plastic_bag` (bags/film) |
| `organic` | `food_scraps`, `leaf` |

The catalog contains **27 descriptions: 16 supported types and 11 competitors**.
These are candidate labels, not independently validated capabilities. Unsupported
descriptions include other materials, ceramics, batteries,
electronics, clothing, people, animals, furniture,
multiple objects, background, and `beverage_carton`. NYC places beverage cartons
with metal/glass/plastic recycling, not mixed paper/cardboard, so cartons retain
`category: null` until the team adds appropriate curated guidance and a category.
See [NYC DSNY carton guidance](https://www.nyc.gov/site/dsny/collection/get-rid-of/metal-glass-plastic-cartons.page).
The competitors reduce forced matches but cannot guarantee recognition of
unfamiliar objects.

### Plastic film: classify material separately from disposal

The earlier `siglip_two_view_v2_material_film` policy introduced the mapping of
the existing `plastic_bag` candidate (bags and wrapping film) to `plastic_other`.
It preserves the model weights,
descriptions, embeddings, preprocessing, and all score thresholds. Clear film
evidence no longer becomes `uncertain` merely because rigid-plastic guidance
does not apply. Agreement on `plastic_other` is enough for a broad result even
when the two views disagree about film versus a rigid cup/container; in that
case `item_type` stays null and guidance is conditional on the item's form.

`get_recommendation(db, category, item_type=None)` selects the film override only
for `plastic_other` plus an accepted `plastic_bag` subtype. It never uses the
first-view `decision.suggested_item_type` as a confirmed subtype. `/scan` saves
the accepted detail; an incompatible subtype is cleared if the final category
differs. The pending user-confirmation endpoint must follow the same rule and
invalidate subtype evidence after any material correction.

Run `python seed.py` with the deployment's database configured to update the six
existing recommendation records. Film guidance is nested under `plastic_other`,
so it adds no category. If the film override is missing, `/scan` reports missing
guidance rather than returning rigid-plastic instructions; `/classify` can still
identify the material. Generic other-plastic guidance distinguishes rigid items
from flexible film and does not assume a subtype.

The guidance follows the project's NYC scope: keep film out of household
recycling; use an accepting store's collection for eligible clean, dry bags/film.
The photo does not establish resin type, cleanliness, or drop-off eligibility.
See [NYS DEC film guidance](https://dec.ny.gov/environmental-protection/recycling-composting/plastic-bag-and-film-plastic-recycling).

### Paper and glass material scope

The v3 policy `siglip_two_view_v3_material_scope` added the mapping of
`other_paper` to `paper` and `other_glass` to `glass`.
Descriptions, vectors, weights, and thresholds
are unchanged. A paper cup/tissue/bag or non-container glass item is no longer
rejected just because an ordinary-paper/bottle recommendation does not apply.
The combined `other_paper` descriptor cannot distinguish bags from tissues;
do not expose it as an exact paper-bag prediction. Paper/glass guidance and reuse
ideas now depend on cleanliness, item form, and intactness. Reseed the same six
records to install these defaults.

The three expanded descriptors (`plastic_bag`, `other_paper`, `other_glass`)
require both view gates. If their weak match is the only support for a confident
baseline, return `uncertain / insufficient_material_evidence` instead of silently
restoring a previously vetoed error. This keeps prior confident material mistakes
rejected. Original-item weak-evidence fallback remains unchanged
and does not guarantee correctness.

The recorded v3 diagnostic on five original webcam frames returned
**2 correct / 0 incorrect / 3 uncertain**. The previous film-only policy accepted
one correctly and left four uncertain. The 22-photo public replay remains
11 correct / 0 incorrect / 11 uncertain. These are seen-photo regression results,
not general accuracy estimates. See the [v3 diagnostic](evaluation/README.md#common-material-webcam-diagnostic-and-scope-fix).

### Current v4: restricted glass context recovery

Policy `siglip_two_view_v4_contextual_glass` first runs the unchanged v3 primary
decision, with the original `item_text_embeddings.npz` and two prompt templates.
It attempts an auxiliary bank only if that decision is `uncertain` and both
complete primary views choose `glass`. Existing accepted decisions, including
baseline fallbacks, and non-glass or mixed primary winners bypass this step.

The auxiliary bank `siglip_handheld_closeup_v1` applies these four templates
uniformly to all **27** catalog descriptions, including negative competitors:

- `this is a photo of {}.`
- `a photo of {}.`
- `a person holding {}.`
- `a close-up photo of {}.`

It reuses the same SigLIP image encoder session, full-frame view, and automatic
85% crop. Both auxiliary views must choose glass and independently clear the
unchanged **0.12 similarity / 0.02 category-margin** gates. Specific subtype
agreement still has its own margin requirement; otherwise a recovered glass
result has `item_type: null` and uses conditional glass guidance. A failed gate,
different winner, unsupported competitor, or unavailable auxiliary inference
retains the primary decision and adds diagnostic context evidence only.

These banks and views provide correlated evidence from one encoder. The same
numeric gates on a different prompt bank do not imply the same calibration or
accuracy. This policy preserves the six frontend categories and the original
bank; it does not establish an item's recycling eligibility. Set
`ML_GLASS_CONTEXT=off` to retain v3 decision behavior without disabling the
primary category cross-check. The policy metadata still identifies the v4 code.

### Optional container wording experiment (default off)

`ML_CONTAINER_PROMPTS=on` selects a separate 27-entry primary text bank. Only four
existing plastic/metal descriptions change; the other 23 vectors and the existing
glass-context bank remain intact. The image encoder, category keys and evidence
gates are unchanged. The response records the selected bank and checksum, including
unavailability; missing or corrupt new vectors do not silently select the old bank.
Explicit `SiglipPredictor(use_container_prompts=True/False)` overrides the environment
for reproducible comparisons. A predictor keeps its choice for its cached session.

The candidate showed limited development recovery but identical broad-material
outcomes on the frozen new public sample. It did not meet the predeclared promotion
criterion and is **not enabled by default**. Misclassification on individual samples
remains unresolved. See the [container comparison](evaluation/README.md#plasticmetal-container-description-experiment-default-off)
for all outcomes, exclusions and reproduction steps. Both banks still use correlated
evidence from the same encoder; different wording is not calibrated new certainty.

## Run it

Use the existing Python 3.12 environment and backend requirements. From `backend/`:

```sh
python -m ml.download_model
python -m ml.download_items
python -m ml /absolute/path/to/item.jpg
```

To require evidence that the optional model actually ran during review, use
`ML_ITEM_REFINEMENT=auto python -m ml --require-refinement /absolute/path/to/item.jpg`.
It exits with an error for disabled/unavailable refinement. A valid uncertain or
fallback decision passes this availability check; recognition is not guaranteed.
If glass context is attempted but unavailable, the flag also exits with an error.
Ineligible images never load the context bank, so a successful strict check on
one such image does not establish that the auxiliary artifact is available.
`ML_GLASS_CONTEXT=off` intentionally skips context and still allows this check of
the primary model.

The FP16 image model is **186,039,516 bytes** (about 186 MB). Installation is
explicit and verifies a pinned checksum. Requests do not download models or send
photos to an external service. The existing ONNX Runtime runs both models on CPU;
there is no additional runtime dependency, tokenizer or PyTorch requirement.
The image model loads once per classifier/worker, lazily, and processes two views
per image. Eligible glass abstentions require two additional passes through the
same session for the auxiliary bank; no second SigLIP session is loaded. The
first request includes model loading time; each worker needs extra memory and
CPU time. Both small text-bank NPZ files are bundled; the context bank is loaded
and verified only when needed. The embedding builder's `--profile context`
selects this bank; see the
[source checksums, profiles, and artifact provenance](ml/data/README.md).

`ML_ITEM_MODEL_PATH` overrides `backend/models/item-siglip2-fp16.onnx`
for the same verified artifact. `ML_ITEM_REFINEMENT` defaults to `auto`: it tries
the optional local model and preserves the broad result if it is unavailable.
`ML_ITEM_REFINEMENT=off` disables the cross-check and restores the original response
shape. In Python, `ImageClassifier(refiner=None)` does the same. The Flask app
loads `.env`; standalone commands need exported environment variables.
The earlier subtype-only policy remains available explicitly as
`ImageClassifier(refiner=ItemRefiner())` from `ml.refinement`; using it with the
current weights/prompts does not reproduce the historical v1 experiment exactly.

To reproduce the original fixed public photo sample and inspect one example:

```sh
python -m evaluation.prepare_item_sample
python -m ml evaluation/local/taco/56.jpg
```

Photo preparation uses public downloads; inference after setup runs offline.
Photos and model weights remain ignored by Git. The three personal HEIC photos
were converted offline for development checks; no personal photos are committed.
The public upload contract remains JPEG/PNG/WebP, at most **8 MiB / 20 megapixels**.
Offline conversion does not add HEIC support to the API.

## Compatible API contract

Top-level `status` remains `identified` or `uncertain`, and `category` remains one
of the six established keys or null. The extension can update the top-level
material, model, candidates, and score when both views support a category; `item` uses that
category's original broad display name. No additional frontend choices are
needed. It preserves
the original response verbatim under `baseline`, including its original score.
`decision` records the policy, thresholds, view evidence, and whether a category
was confirmed, corrected, recovered, or rejected. `refinement` retains a compact
status/candidate summary for existing availability checks. `item_type` is optional
metadata that the frontend may ignore; it is null when only the broad category
is supported. Recommendations remain keyed by the six broad categories, with
a nested backend override for reliably identified plastic bags/film.

For an accepted two-view result, `confidence` is the SigLIP **sigmoid image/text
match score**, computed from the lower category similarity across the two views.
It is not measured accuracy or a calibrated recycling probability.
`confidence_source: "siglip_image_text_match"` distinguishes it from the baseline;
raw cosine similarities remain in the view evidence. The frontend must prefer
`confidence_label: "Model suggestion — confirm material"` over rendering this
number as a percentage. On fallback, the original baseline score is retained.

For a v4 context recovery, the accepted score, candidates, and top-level view
evidence come from the auxiliary bank, never from the baseline or primary-bank
score. `decision.source` is `siglip_contextual_glass` and its reason is
`contextual_glass_recovered`. `decision.contextual_glass` preserves the original
primary decision, auxiliary views, and bank ID/templates/SHA-256; accepted model
metadata also identifies that bank. The original iAny result remains under
`baseline`. An unavailable context attempt leaves the primary response intact
and records `decision.contextual_glass.status: unavailable`, distinct from a
failure of the primary optional model.

| Decision status | Meaning |
|---|---|
| `identified` | Two views support a category; subtype accepted only with extra agreement |
| `uncertain` | Unsupported object or conflicting evidence; no recommendation key |
| `fallback` | Insufficient new evidence; baseline retained |
| `unavailable` | Optional weights/session/output failed; broad result retained |

The original classifier's missing weights still produce HTTP 503;
missing optional refinement weights do not break an otherwise valid response.

## Evidence and remaining work

**Historical v1 result:** the quantized, subtype-only policy used a fixed TACO
convenience sample of 13 development and 19 test images. Its thresholds were
selected on development images before running that test split. It accepted
**3 of 18 supported fine-labeled test items**
(a plastic bottle, food can and cardboard box), and all three matched the labels.
The other 15 supported images received no subtype. One unsupported test image
also received no subtype. Three successes do not establish 100% general accuracy.

Under that historical policy, the broad decision was unchanged: both versions got
**7/19** test decisions correct under the report's metric, which counts abstentions on supported
objects as incorrect. This exposes an existing generalization problem. The
v1 result demonstrates specificity on a few accepted images, not an increase in
overall category accuracy. These numbers do **not** describe v2, whose encoder,
prompts, vocabulary, and decision policy changed.

**V2 before the film-policy update:** on a fixed 22-photo public holdout, correctly accepted
categories increased from **6 to 10**, incorrectly accepted categories fell from
**9 to 0**, and uncertain results increased from **7 to 12**. Nine of the 18
supported objects received correct subtypes. All four unsupported objects were
rejected. This is a small crop-based sample, not a webcam accuracy estimate;
zero observed mistakes does not establish zero real-world error. The change
improves these automatic decisions but has **not solved overall uncertainty**.
See the [evaluation report](evaluation/README.md#webcam-oriented-category-cross-check-v2).

Before the film-policy update, the five-photo webcam diagnostic returned **uncertain for all five
original frames**. It suppressed confident material mistakes without correctly
accepting any of the three targets then within the supported contract. The other
two targets lay outside that version's curated mapping. This is error suppression
without successful recognition improvement on the supported targets. Do not claim
that the teammate's webcam issue is resolved.

**Film-policy regression:** one previously uncertain webcam result became a
correct acceptance. The other eight original webcam frames retained their
previous status/category/subtype. On the same 22 public
photos, the carrier bag is the only changed status/category/subtype: correct
automatic acceptances increase from 10 to 11, uncertain decreases from 12 to 11,
and incorrect acceptances remain zero in this sample. The new manifest explicitly
maps that bag to `plastic_other` (19 supported, three unsupported); historical
reports remain unchanged. These are replays of seen photos, not a fresh holdout
or evidence that the remaining uncertainty or broader webcam issue is solved.
See [film regression](evaluation/README.md#plastic-film-material-policy-regression).

The personal photos are development examples, not a final test set. A separate
public holdout was selected before inference, excluding all source image IDs in
the original sample; its selection and exclusions are recorded in
[holdout provenance](evaluation/webcam-holdout-provenance.json). Further work is
to collect representative phone/webcam photos across physical objects and assess
them separately from tuning. Any further threshold or prompt tuning requires a
fresh held-out evaluation. Multi-item detection, aluminum-versus-steel, plastic
resin, food contamination, and NYC eligibility are not established by this model.

For the team integration:

- **Person 3:** current `/scan` looks up recommendations by `category` plus an
  accepted compatible `item_type` when available
  and returns the additive fields. Scan records now optionally retain `item_type`,
  `model`, `confidence_source`, `confidence_type`, `baseline`, and `decision`
  alongside the existing item and score. Reseed the six records to install the
  nested film override; preserve subtype metadata server-side when the user
  confirms the predicted category, and discard it after a material correction.
  Confirmation, action, and dashboard endpoints remain separate integration work;
  this change adds no endpoint.
- **Sarah:** the draft integration can retain `/classify` and its material
  confirmation flow. Prefer `confidence_label` when supplied, instead of the
  current percentage; continue handling `uncertain` and manual confirmation.
  Never present model scores as measured accuracy. A minimal
  [confidence-label patch](frontend-confidence-label.patch) was checked against
  `feature/full-integration` at `27a30f0`; it is provided for integration and has
  not been applied to that remote branch.
- **Person 4:** install both verified models during build/initialization and include
  the bundled `ml/data/item_text_embeddings.npz` and
  `ml/data/material_context_embeddings.npz`; account for per-worker memory.
  Requests should continue to run without network access.

## Verification

Recorded verification before the v4 context addition on 2026-12-15:
**375 backend tests passed**, with **92.00%**
statement coverage across the ML, backend and evaluation modules; all **4 existing
frontend tests** passed separately. Offline tests inject predictions/sessions;
they do not measure model accuracy. The optional embedding builder was run with
the verified FP16 text artifact, producing the bundled NPZ.
Black formatting and Git whitespace checks passed; Pylint scored **10.00/10**
for the ML modules and evaluation tools.

Real-model `/classify` and `/scan` checks returned HTTP 200 for all three personal
photos. Two received corrected categories, were saved with their original
prediction provenance, and retained two category-based crafts. The unsupported
target returned `uncertain` and was not saved by `/scan`.
These checks used an in-memory MongoDB test double, not a deployed database.
Invalid bytes returned HTTP 400. The existing frontend branch's confidence-label
patch now covers both confirmation and result displays. Application, JavaScript
syntax, and six DOM-stub display checks passed, but it was not browser-tested.

After retaining only broad display names, all 22 public holdout images were
replayed with the real model. Only top-level `item` strings differed from the
frozen report; categories, scores, decisions, and diagnostic subtype fields
matched exactly. This checks compatibility, not an additional accuracy gain.

The review CLI was also checked with real weights: `--require-refinement` succeeds
when both models run, and exits with code 1 when refinement is disabled or its
model file is missing. The ordinary CLI still returns the baseline with an
`unavailable` decision when optional weights are absent. These checks validate
availability reporting, not recognition accuracy.

From `backend/`, after installing `requirements-dev.txt`:

```sh
python -m pytest tests --cov=ml --cov=app --cov=scans --cov=recommendations --cov=seed --cov=evaluation.compare_items --cov=evaluation.prepare_item_sample --cov-report=term-missing --cov-fail-under=80
python -m black --check ml evaluation/compare_items.py evaluation/prepare_item_sample.py tests
```

For linting the optional builder too, install `requirements-item-build.txt`, then:

```sh
python -m pylint --persistent=n ml evaluation/compare_items.py evaluation/prepare_item_sample.py
```

Run the existing frontend suite in a separate process from `frontend/` with
`python -m pytest tests`.

## Model provenance

This extension uses Google's [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224)
(Apache-2.0) through the [ONNX Community conversion](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX),
revision `dedd1e35000301332db9d8d769b3c0f9d5af72ad`.
The current FP16 image artifact SHA-256 is
`a1959f7bd3993a607e48839f6d01e25b876fe76afda301b028b78eef68aabd95`.
Updated English descriptions and templates are encoded with the matching FP16
text model at build time. The score head uses scale `112.66889953613281` and bias
`-16.771724700927734` from the same pinned model revision. See
[embedding provenance, score-head sources, and reproducible build](ml/data/README.md).
The original iAny attribution in [ML_README.md](ML_README.md) still applies.
