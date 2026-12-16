# Real-model evaluation

The current default is the [v4 glass policy](#contextual-glass-recovery-current-v4).
The [organic experiment](#organic-description-experiment-default-off) and container
experiment remain off by default. Earlier results are retained as historical
baselines; they use different policies and artifacts.

The current UI contract uses the original six broad item names. Recorded v2 raw
outputs below predate this display-only change and may contain specific item
names. Replaying all 22 public holdout images confirmed that only the top-level
`item` name changed: categories, scores, decisions, and diagnostic `item_type`
values matched exactly. This regression check is not a new accuracy experiment.
Broad-category correctness, incorrect acceptance, and uncertainty are the primary
review metrics; subtype results are auxiliary diagnostics.

## Original broad-model smoke check

Recorded on 2026-12-14 UTC using Python 3.12.14, ONNX Runtime 1.32.0,
NumPy 2.5.5, Pillow 13.0.0, on macOS ARM64 CPU. Defaults: minimum top score 0.70,
minimum top-two margin 0.15. Full raw outputs, image hashes and available timings
are in [smoke-results.json](smoke-results.json).

| Image | Result | Top model score | Interpretation |
|---|---|---:|---|
| `metal/metal1.jpg` | identified: metal | 0.9879 | Correct broad category |
| `glass/glass1.jpg` | identified: glass | 0.9884 | Correct broad category |
| `plastic/plastic1.jpg` | uncertain | 0.5042 | Low score; ask user to confirm |
| `paper/paper1.jpg` | identified: paper | 0.8280 | Correct broad category |
| `cardboard/cardboard1.jpg` | identified: paper | 0.9992 | Expected merged paper/cardboard class |
| `trash/trash1.jpg` | uncertain | 0.5929 | Unsupported top class `other` |
| NASA astronaut | uncertain | 0.5215 | Low score on this out-of-scope example |

This proves that actual pinned weights execute and that the integration handles
these examples. **It is not a generalization benchmark or an accuracy claim.**
TrashNet contributed training data to this model. One rejected unrelated image
does not establish reliable detection of unfamiliar images. No threshold was
tuned to these results.

## Reproduce

Download the [original TrashNet archive at commit 6fa2b878c6c1b4304b91109070ce0edf9279bb31](https://raw.githubusercontent.com/garythung/trashnet/6fa2b878c6c1b4304b91109070ce0edf9279bb31/data/dataset-resized.zip).
Its observed SHA-256 is
`0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2`.
Extract the six named images under `dataset-resized/`, then run
`python -m ml /absolute/path/to/the/image.jpg` from `backend/` after model setup.
Images are not committed here. TrashNet is MIT licensed, copyright 2017 Gary
Thung; preserve its [license notice](https://github.com/garythung/trashnet/blob/6fa2b878c6c1b4304b91109070ce0edf9279bb31/LICENSE)
if redistributing images.

The negative example is [scikit-image v0.24.0 astronaut.png](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png),
identified as a public-domain NASA image in the [scikit-image data documentation](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).

For independent evaluation, use new photos and include metal, glass, organic,
paper/cardboard, plastic bottles, other plastic, and unrelated objects. Record
ground truth, returned category, top score, and whether the model abstains.
Keep those evaluation images separate from any images used to choose thresholds.

## Historical item refinement comparison (v1)

Recorded on 2026-12-15 with the original broad classifier and the optional
SigLIP 2 refinement stage, using the same local Python/ONNX CPU environment.
The original broad thresholds stayed at 0.70/0.15. The refinement thresholds
(cosine similarity 0.12, top-two margin 0.02) were selected on the development
split and frozen before the held-out test run. No training or fine-tuning occurred.

| Metric | Development | Held-out test |
|---|---:|---:|
| Total images | 13 | 19 |
| Supported images with fine labels | 10 | 18 |
| Unsupported images | 3 | 1 |
| Correct broad decisions, both versions | 9/13 | 7/19 |
| Specific items accepted by original version | 0 | 0 |
| Specific items accepted by enhanced version | 5/10 | 3/18 |
| Correct among accepted specific items | 5/5 | 3/3 |
| Unsupported images accepted as a specific item | 0/3 | 0/1 |

The original version has no `item_type` field: its zero subtype count is a schema
baseline, not zero ability to recognize all objects. Broad accuracy counts an
abstention on a supported item as incorrect and a rejection of an unsupported
item as correct. The baseline and enhanced broad decisions are identical.
Both versions incorrectly accepted one unsupported image at the broad level in
each split. Adding the refinement stage does not repair that original decision.

The test set's **3/18 subtype coverage (16.7%)** is the most relevant improvement
measure here. Its three accepted labels were `plastic_bottle`, `food_can`, and
`cardboard_box`. Three correct predictions are insufficient to claim general
100% subtype accuracy. The low original-category success rate and the conservative
refinement gates limit coverage. Report failures and abstentions alongside
successes; do not present this as an overall accuracy improvement.

Full outputs, input hashes, model revisions, scores and timings:

- [Development results](item-development-results.json)
- [Held-out test results](item-test-results.json)
- [Fixed photo manifest and human label mapping](item-sample-manifest.json)
- [Selection provenance and exclusion](item-sample-provenance.json)

### Dataset and limitations

The source is [TACO](https://github.com/pedropro/TACO), using its
[pinned annotations](https://github.com/pedropro/TACO/blob/70479ad9adc3da971a8ae75ac97eb1026910eec7/data/annotations.json)
and a [pinned public image mirror](https://huggingface.co/datasets/pictograph/taco/tree/bfac5b10c53ae66922a252bd00a4eacb95a43591).
The manifest was selected before inference: first three qualifying annotation IDs
per chosen category, distinct source images, bounding-box sides at least 100 px,
and bounding-box area at least 5% of the source image. First occurrences went to
development, next occurrences to test. Some categories had fewer qualifying
images. One of the 33 selected photos was excluded before inference because the
mirror dimensions did not match the annotation, leaving 32.

Crops use supplied ground-truth boxes plus a 10% margin, saved as RGB JPEG quality
95. They can still include other objects. This measures classification on supplied
crops, not object detection or a phone-camera workflow. Public vision pretraining
may include related data. The sample is small, not representative of NYC users,
does not cover every candidate subtype, and contains very few unsupported objects.
It is not a statistically reliable generalization benchmark. Source annotations
do not specify image licenses; only manifests/results are included in Git, not
the photographs.

### Reuse the original sample

The following commands now use the current v2 classifier. They reuse the original
sample but do not reproduce the historical quantized v1 outputs above.

From `backend/`, after installing the existing requirements:

```sh
python -m ml.download_model
python -m ml.download_items
python -m evaluation.prepare_item_sample
python -m evaluation.compare_items --manifest evaluation/item-sample-manifest.json --split development --output evaluation/local/development-rerun.json
python -m evaluation.compare_items --manifest evaluation/item-sample-manifest.json --split test --output evaluation/local/test-rerun.json
```

The preparation command explicitly downloads the pinned public images, validates
dimensions, reproduces crops, and verifies hashes. It reuses matching local crops
and refuses to overwrite corrupt files. Crop byte hashes can depend on the JPEG
encoder; the recorded environment used Pillow 13.0.0. Model inference does not
access the network. Evaluation fails on inference errors or unavailable refinement
weights instead of silently counting missing models as zero coverage.

To evaluate your own new photos, provide a JSON list with `image` (relative to the
manifest), `category` (existing key or null for unsupported), `item_type` (fine
label or null), `split` (`development` or `test`), and `item_id` (physical object
identity). Keep all views of one object in one split. Use development data for
changes and reserve a new test set for the final comparison. The tool rejects
duplicate image paths and item identities that cross splits.

## Webcam-oriented category cross-check (v2)

Recorded on 2026-12-15. The original material classifier and its 0.70 confidence /
0.15 margin gates are unchanged. The added stage uses verified FP16 SigLIP 2
weights, revised descriptions, and full-image/85%-center-crop agreement. Each view
must clear cosine similarity 0.12 and category margin 0.02. It can correct an
identified category or recover an uncertain result, and abstains on conflicting
evidence. A beverage-carton competitor prevents some unsafe paper matches.
No model training or fine-tuning occurred.

### Three personal photos: development diagnostics

The same full-frame JPEG bytes were used for each before/after pair. HEIC files
were decoded locally, orientation applied, and resized to a maximum edge of
1280 pixels, JPEG quality 92. Two source files exceed the API's 20-megapixel
limit. Conversion does not add HEIC support to the JPEG/PNG/WebP upload contract.
Personal images, converted files, and detailed private results stay in ignored
`evaluation/local/`.

On this three-image development group, the original classifier returned
0 correct automatic materials / 3 incorrect / 0 uncertain. The v2 cross-check
returned 2 correct / 0 incorrect / 1 uncertain. The remaining target was outside
the supported material contract. Individual filenames and personal-image results
are omitted from this shared report.

Original percentages are model scores, not correctness probabilities. New
accepted results use a sigmoid image/text match score and a confirmation label;
that score is also not measured accuracy and should not be displayed as such.
Cartons are intentionally not assigned a recommendation category: NYC puts
cartons with metal/glass/plastic recycling, not mixed paper/cardboard, and the
current six category keys cannot express that distinction. See
[NYC DSNY guidance](https://www.nyc.gov/site/dsny/collection/get-rid-of/metal-glass-plastic-cartons.page).
The diagnostic carton name does not mean the current frontend automatically
shows a supported carton prediction.

Five derived variants per photo (JPEG qualities 92 and 55, brightness factors
0.85 and 1.15, and a 640-pixel maximum edge) preserved these three v2 outcomes.
These are 15 correlated checks of the same three photos, not 15 independent
objects or a live-webcam stability benchmark. The user photos informed development
and are not held-out evidence.

### New fixed public holdout

The [protocol](webcam-validation-protocol.json) froze the model artifacts,
descriptions, thresholds, and decision policy before inference on a newly selected
sample. All source images in the original 32-image sample were excluded. Selection
followed annotation order and the same size/crop rules, without examining model
outputs. Of 27 selected photos, five had incompatible mirror dimensions and were
excluded before inference without replacements. The remaining 22 photos contain
18 supported objects and four unsupported objects (three cartons and one bag).

| Outcome | Original classifier | v2 cross-check |
|---|---:|---:|
| Correct automatically accepted categories | 6/22 | 10/22 |
| Incorrect automatically accepted categories | 9/22 | 0/22 |
| Uncertain / not automatically accepted | 7/22 | 12/22 |
| Correct accepted subtypes among supported objects | 0/18 | 9/18 |
| Unsupported objects incorrectly accepted | 2/4 | 0/4 |

The first three rows partition the full sample. Of v2's 12 uncertain results,
eight are supported objects still needing confirmation and four are appropriate
unsupported-object abstentions. The baseline has no subtype field. Under the
older report's combined metric (correct supported classifications plus correct
unsupported abstentions), results are 8/22 versus 14/22.

This sample shows more correct automatic classifications and fewer confident
mistakes, **but total uncertainty increased from 7 to 12**. It does not establish
that the webcam issue is solved or that real-world error is zero. These are
annotated public crops, not webcam frames; the sample is small and public data may
overlap vision pretraining. No policy or prompt was retuned after viewing these
results. Further tuning requires another fresh holdout.

Median observed per-image runtime was about 17 ms for the original classifier
and 156 ms for the enhanced pipeline in this local sequential CPU run. These are
observations, not deployment latency guarantees; first-use loading and worker
memory need separate consideration.

- [Full per-image outputs, hashes, scores, and timings](webcam-holdout-results.json)
- [Fixed manifest and labels](webcam-holdout-manifest.json)
- [Selection, source revisions, and exclusions](webcam-holdout-provenance.json)

From `backend/`, after installing both model artifacts:

```sh
python -m evaluation.prepare_item_sample --manifest evaluation/webcam-holdout-manifest.json
python -m evaluation.compare_items --manifest evaluation/webcam-holdout-manifest.json --split test --output evaluation/local/webcam-holdout-rerun.json
```

The remaining validation needs new actual webcam frames across different physical
bottles, cans, paper, lighting, backgrounds, and camera devices, including the
teammate's glass/plastic and paper/organic failure cases. Keep physical objects
separate between development and evaluation and report uncertainty alongside
incorrect and correct automatic decisions.

### Four user-supplied webcam photos

Four additional webcam JPEGs were evaluated on 2026-12-15 with the same frozen
v2 model, prompts, and thresholds. The primary comparison uses the original
2656 x 1770 JPEG bytes without resizing or re-encoding before the normal model
preprocessing. Material labels were provisional visual interpretations; exact
subtypes were not established for every target.

Among the three objects with supported material categories, correct automatic
classifications increased from one to two. Across all four images, the original
model returned **1 correct / 1 incorrect / 2 uncertain**, and v2 returned
**2 correct / 0 incorrect / 2 uncertain**. The unsupported target remained
outside the material contract. Objects may overlap earlier diagnostics; these
same-session photos are not an independent accuracy benchmark.

A separate framing diagnostic used a single fixed guide box for all four photos
and manually annotated object boxes. Both sets of boxes were recorded before
inference. The fixed guide kept 25%-68% of image width and 12%-95% of image height;
it is an experimental input crop, not an implemented camera feature or detector.
With that guide, v2 correctly accepted the three supported material categories
and kept the unsupported target uncertain. An unverified predicted subtype was
not counted as a correct fine-grained identification.

Tighter manual object crops recovered some material predictions but also changed
a previously correct acceptance to uncertainty. V2 additionally corrected a
confident wrong material prediction on a derived crop. These mixed outcomes support
testing better subject framing; they do not justify globally cropping more
aggressively, lowering gates, or treating the cropped outputs as independent
test images. JPEG crops used quality 92. No production behavior was changed.

Detailed outputs, input hashes, source paths, crop coordinates, and the frozen
code/artifact hashes remain private under ignored
`evaluation/local/`. The personal photographs are
not committed or uploaded. At `feature/full-integration` revision `27a30f0`, the
frontend sends the whole video frame without an additional crop or mirror;
the backend models perform their documented 224-pixel preprocessing. A visible
capture guide with a matching input region and preview is a next experiment,
requiring new examples with different objects and placements before adoption.

### Five further webcam photos: results before the film mapping update

Five original 1200 x 800 JPEGs were evaluated with unchanged models, prompts,
thresholds, and broad display names on 2026-12-15. The user clarified several
intended targets after inference. A physical object repeats a previous session,
so these are development diagnostics rather than independent held-out objects.

**All five original full frames were uncertain before the film mapping update below.** For the three explicit
targets within the then-supported contract, both versions correctly accepted
zero categories. Incorrect acceptances fall from two to zero, while uncertain
results rise from one to three. This demonstrates suppression of the paper
misclassifications, not improved successful recognition on this group.

Two targets were outside that version's curated recommendation mapping, which
limited `plastic_other` to rigid plastic and `paper` to clean ordinary
paper/cardboard. Their rejection followed that contract but left those targets
unhandled. Do not count this as successful material recognition or infer that
those materials are inherently unrecognizable. Material identity alone does not
establish recycling eligibility or identify the material of separate packaging.

In a separate, post-test diagnostic, manually cropping the three supported
targets recovered one material prediction; two remained uncertain.
These crops are not automatic detections, new independent photos, or replacement
test outcomes. Framing alone did not resolve the group. Current organic
descriptions cover food scraps, fruit
peels, and a leaf. Broader food examples are a development hypothesis to evaluate
on fresh objects, not a demonstrated fix.

Private inputs, confirmed labels, raw outputs, hashes, and diagnostic crop boxes
remain under ignored `evaluation/local/`. No prompt
or threshold was tuned to make these photos pass. This group includes no new
plastic water bottle or ordinary sheet of paper and does not reproduce the
teammate's repeated-capture cases. The current version is reviewable as an
experiment but **cannot be presented as having solved webcam accuracy or
uncertainty**.


## Plastic film material policy regression

The user authorized classifying bags/film under the existing `plastic_other`
material while keeping item-specific guidance in the backend. The policy is now
`siglip_two_view_v2_material_film`. The only model-policy change is the category
mapping of the existing `plastic_bag` description; weights, embeddings, prompts,
preprocessing and thresholds are unchanged. The API still has six categories.

The same 22 public photos were replayed under the revised material contract:

- [Manifest](plastic-film-regression-manifest.json): the one annotated carrier
  bag now has `category: plastic_other` and `item_type: plastic_bag`. There are
  19 supported objects and three unsupported cartons. No images were replaced.
- [Pre-inference protocol](plastic-film-regression-protocol.json): records the
  scope change, code/embedding hashes, and unchanged thresholds.
- [Raw results](plastic-film-regression-results.json): all 22 photos, including
  uncertain results. Original `webcam-holdout-*` evidence is preserved.

| Same public photos | Prior two-view policy | Film-aware policy |
|---|---:|---:|
| Correct automatic material predictions | 10 | 11 |
| Incorrect automatic material predictions | 0 | 0 |
| Uncertain | 12 | 11 |

Only the carrier bag changed status/category/subtype. It now returns
`plastic_other / plastic_bag`. This replay measures a deliberate material-policy
fix on already-seen photos; it is **not a fresh holdout or a new accuracy claim**.

The nine original user webcam JPEGs were also replayed without cropping or
re-encoding. One previously uncertain material was correctly accepted, and the
other eight retained their prior status/category/subtype. In the most recent
five-photo group, the outcome became **1 correct / 0 incorrect / 4 uncertain**.
Those remaining failures were unresolved at this stage.

Real-model HTTP checks on the recovered result returned 200 from `/classify` and
`/scan`. The scan selected the verified subtype's disposal override and two reuse
ideas, and saved its subtype. A missing film recommendation override returned
503 without an additional saved scan. The database was an in-memory test double, not a deployed
instance. Private replay and API logs are ignored under `evaluation/local/`.

Run `python seed.py` before deployment to update generic other-plastic guidance
and install the nested film override in the existing six records. The guidance
keeps bags/film out of household recycling, and directs only accepted clean, dry
types to store collection; image recognition does not verify drop-off eligibility.
Source: [NYS DEC film guidance](https://dec.ny.gov/environmental-protection/recycling-composting/plastic-bag-and-film-plastic-recycling).


## Common-material webcam diagnostic and scope fix

Five further original 1200 x 800 webcam JPEGs were evaluated before any change.
Labels are visual broad-material interpretations, not confirmation of exact
item use or recycling eligibility. Some objects/backgrounds repeat previous
sessions; individual targets are omitted from this shared report.

Development evidence exposed an unsupported mapping even when both views cleared
the existing 0.12 similarity and 0.02 margin gates. The historical v3 policy
`siglip_two_view_v3_material_scope` maps `other_paper` to paper and `other_glass`
to glass. It changes no prompts, embeddings, weights, thresholds, or input image
preprocessing. The combined other-paper description does **not** establish an
exact paper-bag subtype or eligibility for mixed-paper recycling.

Simply changing the mapping restored prior confidently incorrect baseline
material predictions: weak other-paper evidence could
now look like baseline agreement. The final policy prevents this regression by
requiring both gates for the three expanded material descriptors, rather than
allowing weak matches to endorse a confident baseline. Original-item fallback
remains unchanged. Unit tests cover high-similarity/low-margin cases, one-view
failures, and preservation of the original weak-fallback behavior.

Final original-frame outcomes are **2 correct acceptances, 0 incorrect
acceptances, and 3 uncertain**, versus baseline **1 / 1 / 3** and the prior
film-only policy **1 / 0 / 4**. This is still inadequate coverage for reliable
common-object webcam recognition; neither zero observed errors nor correct
material identification proves general accuracy or disposal eligibility.

All nine prior original webcam frames were replayed: one additional material was
accepted, prior correct acceptances remained, and earlier confident errors were
not restored. The 22 public regression photos retain identical status/category/subtype outcomes
(**11 correct / 0 incorrect / 11 uncertain**) under the film-aware manifest.
[Protocol](material-scope-regression-protocol.json) and
[raw public outputs](material-scope-regression-results.json) record this seen-data
regression; it is not a new held-out evaluation.

A single post-test 70% centered crop was applied consistently to all five images
as a framing diagnostic. Only one target was identified correctly, and another
previously accepted result became uncertain. Cropping did not solve this group and is
not included in production preprocessing. No manual or diagnostic crop replaces
an original-frame test outcome.

Real-model `/scan` checks returned HTTP 200 for three accepted cases, with
conditional paper/glass guidance, two conditional reuse
ideas, and saved metadata in an in-memory database. The six category keys and
response structure remain unchanged. Deployment must reseed the six records;
no deployed database or teammate frontend was modified. The private images and
logs remain under ignored `evaluation/local/`.

Paper guidance distinguishes clean paper and dry paper cups from soft tissues,
napkins, and paper towels; glass guidance distinguishes bottles/jars from other
objects and excludes broken items from crafts. Sources:
[NYC paper/cardboard guidance](https://www.nyc.gov/site/dsny/collection/get-rid-of/mixed-paper-cardboard.page),
[NYC glass/container guidance](https://www.nyc.gov/site/dsny/collection/get-rid-of/metal-glass-plastic-cartons.page).

## Contextual glass recovery (current v4)

`siglip_two_view_v4_contextual_glass` preserves the preceding material policy
and its original text bank. Only a final uncertain result whose two original
view winners are glass can use a second bank. That bank adds the same generic
handheld and close-up templates to **all 27 existing descriptors**. Both views
must still choose glass, with cosine at least 0.12 and category margin at least
0.02. Existing accepted results and other primary candidates are unchanged.
No weights were trained and no frontend category was added. The two banks use
the same encoder and are correlated evidence; unchanged numerical gates do not
establish unchanged calibration.

Several alternatives were tested on development photos. Generic glass wording
alone did not improve the webcam glass cases. Replacing the entire primary bank
with the contextual bank recovered glass but also turned a plastic bottle into
glass and lost previously correct predictions. That unrestricted replacement
was rejected. The final recovery gate was fixed before the new public holdout
was run. [Frozen protocol](glass-validation-protocol.json) records the selected
policy, artifacts and pre-inference hashes; subsequent lint-only cleanup
is recorded separately without changing the decision rules.

### Existing webcam development photos

The 14 original frames include six glass frames, repeated physical objects and
a shared background. They were already used during development and are
**not an independent webcam test set**.

| Outcome, 14 original webcam frames | Original model | Previous material policy | Current v4 |
|---|---:|---:|---:|
| Correctly accepted material | 3 | 6 | 8 |
| Incorrectly accepted material | 4 | 0 | 0 |
| Uncertain | 7 | 8 | 6 |
| Correctly accepted glass / glass frames | 1 / 6 | 2 / 6 | 4 / 6 |

Four frames entered the new recovery path; two were correctly recovered and
two remained uncertain. This does not establish recognition of every glass shape.
The three prior phone photos retain the same two correct acceptances and one
uncertain outcome. Private inputs and complete outputs stay
under ignored `evaluation/local/` and are not included in the repository.

All 54 previously seen public crops retained their status, material and subtype
relative to the prior policy. A previously accepted plastic-food-container-to-metal error
still exists according to its source label. Earlier prose incorrectly called this
a plastic cup; the source category is `Spread tub`. See the
[follow-up diagnosis](material-error-diagnosis.json). The oldest frozen 32-photo manifest also labels carrier bags as
unsupported under an obsolete scope; its old aggregate accuracy should not be
presented as current material accuracy. No historical manifest or report was
overwritten. This regression verifies unchanged predictions, not universal
correctness.

### Fresh public holdout

[Manifest](glass-holdout-manifest.json),
[selection/provenance](glass-holdout-provenance.json), and
[complete three-system results](glass-holdout-results.json) are included for review.
Images were selected and labeled before inference, with source IDs excluded
from all earlier selected public sets. Of 45 preselected images, 10 failed the
source-dimension check and were excluded before inference without replacement.
The 35 remaining photos contain 31 supported targets and four unsupported drink
cartons, including five glass bottles and 18 plastic targets. Both selected
broken-glass photos failed the dimension check, so this set has **no non-bottle
glass**. These are annotated crops of public TACO litter photos, not webcam
captures. Pretraining overlap is unknown.

| Outcome, 35 new public crops | Original model | Previous material policy | Current v4 |
|---|---:|---:|---:|
| Correctly accepted material | 17 | 21 | 21 |
| Incorrectly accepted material | 12 | 0 | 0 |
| Uncertain | 6 | 14 | 14 |
| Correctly accepted glass / glass bottles | 3 / 5 | 4 / 5 | 4 / 5 |
| Plastic incorrectly accepted as glass | 1 | 0 | 0 |

Exactly **one** photo qualified for the auxiliary path: a plastic target. The
context bank rejected it, preserving uncertainty. There were **zero recoveries**,
so this holdout does not independently demonstrate improved glass recall or
measure recovery precision. It shows no observed regression on this small set;
it cannot establish zero future false positives. All four unsupported cartons
remained uncertain. Ten supported targets also remained uncertain.

Reproduce the public evaluation from `backend/`, after installing both model
artifacts as documented in the review guide:

```sh
python -m evaluation.prepare_item_sample --manifest evaluation/glass-holdout-manifest.json
python -m evaluation.compare_glass --manifest evaluation/glass-holdout-manifest.json --split test --output evaluation/local/glass-review-results.json
```

The evaluator runs original MobileNet, the primary policy with glass context
disabled, and the enhanced policy independently. It records all three outputs
and eligibility from the unrecovered primary result. It fails on unavailable
primary inference, missing/unavailable eligible context, or an existing output
path. Do not tune on this now-observed holdout and reuse it as fresh validation.

Real-model HTTP checks on two recovered glass frames and one unresolved frame
returned 200 from both `/classify` and `/scan`. The recovered scans stored both
primary and context evidence and returned conditional glass guidance; the
uncertain scan was not saved. These checks used an in-memory database, not the
deployed service or teammate's browser. The current backend suite has **461
passing tests and 96.87% coverage**, including the new three-system evaluator;
these behavioral tests do not measure image recognition accuracy.

This is an incremental candidate for teammate review. Further accuracy claims
need new physical glass and plastic objects across cameras, lighting and
backgrounds, with complete frames held out before development. Representative
object-level validation is required; enumerating every possible object shape
is neither necessary nor feasible.

### Follow-up: remaining plastic/metal confusion

A separate download of the original public source reproduced the disputed crop
byte for byte. Its frozen annotation is `Spread tub`, mapped to
`plastic_other` / `plastic_food_container`; no image/crop mismatch was found.
The source label and historical outputs remain unchanged. A visual impression
or agreement between models is not enough to relabel the material.

The current primary and contextual text banks both choose metal on both fixed
views and clear the existing gates. Both banks share one encoder, so these are
correlated predictions, not independent material confirmation. Applying the same
contextual bank again
would therefore not correct this case. This was a diagnostic run only; accepted
metal still bypasses the production glass-recovery path.

A saved-output counterfactual also checked a blanket rule rejecting every
identified-baseline/category disagreement. It would suppress this error but
turn several currently correct acceptances into uncertainty. That rule was not
adopted: rejection is not correct recognition. No production thresholds, model
weights, or material labels changed during this investigation.

The [diagnosis record](material-error-diagnosis.json) contains source verification,
artifact hashes, scores, and the counterfactual. Further improvement needs
verified plastic/metal comparisons and evaluation on new objects and camera
conditions. This known image is development evidence, not a fresh holdout.

## Plastic/metal container-description experiment (default off)

This experiment changes four material descriptions in a separate text bank:
metal beverage can, metal food can, plastic food tub, and disposable plastic cup.
The other 23 vectors are byte-for-byte identical to the original primary bank.
There are still six material keys and 27 competing descriptions; no category,
per-photo override, additional image-encoder pass, or relaxed threshold was added.
The original and glass-context artifacts remain unchanged. No fine-tuning occurred.

Two predeclared wording variants were compared on previously seen images. The
simpler material-explicit bank recovered a small number of correct decisions
without losing existing correct material decisions. A larger description ensemble
was not selected because it lost a previously correct plastic-bottle decision.
The [development record](container-development-summary.json) includes both variants
and their limitations. The existing source-labeled plastic-food-container/metal
error was not corrected by either variant.

The selected candidate and the promotion rule were
[frozen before inference](container-validation-protocol.json). A separate preparer,
without model predictions, selected 26 new source images and then froze a six-image
food-container supplement to improve target coverage. All prior selected source IDs
were excluded, including earlier unavailable photos. Of 32 preselected sources,
15 passed source/mirror pixel, dimension, orientation and visual-label checks;
12 official source URLs were inaccessible and five mirrors had incompatible
dimensions. There were no replacements or prediction-based exclusions.

The available set contains seven metal drink cans, four plastic bottles, and four
other-plastic targets (one cup and three food-container examples). No food can
survived source verification. It contains no glass, paper, organic or unsupported
targets. These are annotated public crops, not webcam frames. Disjoint source IDs
do not establish different physical objects or absence from model pretraining.

The existing policy and the candidate returned identical material decisions:
12 correct acceptances, no wrong acceptances and three uncertain results. There
were no correct recoveries, lost correct decisions, or new plastic/metal confusions.
The original baseline returned five correct, four wrong and six uncertain results;
that baseline-to-current difference belongs to the earlier cross-check work, not
to this candidate. The new bank therefore **did not pass the improvement criterion
and stays off by default**. Zero observed errors on this small set is not a general
accuracy or zero-error claim. No prompts, gates, labels or samples were changed
following these results.

Reviewable evidence:

- [Frozen selection](plastic-metal-holdout-protocol.json) and
  [container supplement](plastic-metal-holdout-supplement-protocol.json).
- [Source/visual checks and exclusions](plastic-metal-holdout-provenance.json) and
  [available manifest](plastic-metal-holdout-manifest.json).
- [Complete comparison](plastic-metal-holdout-results.json) and
  [promotion decision](container-validation-outcome.json).

To reproduce locally from `backend/` after installing the existing model weights:

```sh
python -m evaluation.prepare_item_sample --manifest evaluation/plastic-metal-holdout-manifest.json
ML_GLASS_CONTEXT=on python -m evaluation.compare_materials --manifest evaluation/plastic-metal-holdout-manifest.json --output evaluation/local/container-review-results.json
```

The runner explicitly selects the original and container banks, regardless of
`ML_CONTAINER_PROMPTS`. It checks frozen photo hashes before inference, preflights
all needed banks, uses one shared baseline output, and refuses unavailable models
or overwriting a report. Wrong-to-uncertain transitions remain abstentions, not
correct recognitions. Recorded timings separate refinement from baseline inference
and are not deployment latency measurements. Historical results remain unchanged.

For interactive comparison, use `ML_CONTAINER_PROMPTS=on`; omit it or set it to
`off` to retain current default decisions. The experiment is ready for teammate
comparison, but further general improvement is unproven. New labeled objects and
capture conditions are needed before tuning and another independent evaluation;
this holdout is now seen data and must not be reused as a fresh final test.

## Organic-description experiment (default off)

Recorded on 2026-12-16 UTC / 2026-12-15 EST. This changes **one text vector**, not
model weights: `food_scraps` has the optional description `food, including whole
fruit or vegetables, leftovers and food scraps`. All other 26 vectors, the leaf
entry, negative competitors, six material keys, original model, all gates and
glass recovery remain unchanged. There is no per-photo exception or new frontend
category. No training or fine-tuning occurred.

Two generic variants were predefined and evaluated on 122 already-seen mixed
inputs. Both retained the current 71 correct / 1 wrong / 50 uncertain outcomes;
all five organic development targets remained uncertain. The production predictor
reproduced the chosen variant and current status/category/subtype outcomes on all
122 inputs. This is development regression, not an independent accuracy estimate.
Neither variant passed the improvement criterion. The simpler single-description
variant was frozen for exploratory public testing, with default activation ruled
out by the failed development gate. See the aggregate
[development record](organic-development-summary.json); private image details are
omitted and remain local.

### Independent sources and selection

The [source protocol](organic-holdout-protocol.json) fixed 32 selections before
image download or inference. Within each RealWaste category, evenly spaced numeric
file positions were selected; Fruits-360 uses one fixed middle-position Test
frame from each of eight prelisted produce categories. Author revisions are
pinned. The [provenance](organic-holdout-provenance.json) records all selections,
source labels, visual review, licenses, exclusions, hashes and attribution.

- [RealWaste, Single, Iranmanesh and Raad](https://github.com/sam-single/realwaste/tree/156e8e9154eeb163df30fcfd767f55b19633bb06):
  23 retained images, including eight food-organic targets and paper/plastic/metal/
  glass/unsupported controls. These are waste-facility images, mainly on a light
  soiled tabletop; they are not household webcam frames.
- [Fruits-360 original size, Mihai Oltean](https://github.com/fruits-360/fruits-360-original-size/tree/d08d3d5b1abfdace697870b0f6aeee0a4edb74b4):
  eight retained controlled-background produce images, reported as a separate group.

All downloads passed pinned Git-blob identity, byte-size, dimension and orientation
checks. One ambiguous source material was excluded **before inference**, without
replacement; 31 images remained. All labels were reviewed before predictions.
There were no exact duplicates of previous local evaluation images or within this
sample. Images remain ignored and are not redistributed in Git. RealWaste's author
README says CC BY-NC-SA 4.0 while the UCI listing says CC BY 4.0; the provenance
preserves this discrepancy and the author's notice for these files. Fruits-360
states CC BY-SA 4.0. Source licenses and citations accompany the download manifest.

### Observed outcomes

All 31 available images were evaluated once with a shared original-model result
per image. Original source bytes were retained; there were no custom crops or
retakes. The [validation protocol](organic-validation-protocol.json) froze code,
banks, gates, manifest and promotion criteria before running. The
[full results](organic-holdout-results.json) retain every output and the
[outcome audit](organic-validation-outcome.json) verifies unchanged artifacts.

| Outcome on this small sample | Original classifier | Current default | Organic experiment |
| --- | ---: | ---: | ---: |
| Correct automatically accepted | 11 | 9 | 12 |
| Incorrect automatically accepted | 2 | 0 | 0 |
| Uncertain | 18 | 22 | 19 |
| Correct organic accepts, out of 16 targets | 7 | 4 | 7 |

The first three rows partition all 31 cases. The candidate retained every currently
correct acceptance and added no nonorganic-to-organic false acceptance. **All
three recoveries came from controlled-background produce**: that group changed
from three to six correct organic accepts out of eight. RealWaste remained one
correct organic accept out of eight, with no change to its other material results.

All three recoveries use the existing **baseline fallback**, preserving original
organic predictions that were already correct but had been vetoed by the current
cross-check. They do not clear both two-view evidence gates. This is a reduction
in unnecessary vetoes on these examples, not three independent strong organic
cross-check confirmations. The original model's correct count and errors remain
visible in the table so that abstention is not presented as successful recognition.

The development and real-waste improvement gates were not met. **Keep
`ML_ORGANIC_PROMPTS=off` by default.** The candidate is available for comparison,
but does not resolve organic recognition in the private webcam development set.
No model, prompt, gate, source selection or label was changed after this run.

This is a small convenience sample, with only 15 nonorganic controls and no plastic
film coverage. Backgrounds, source collection and objects are limited. Public
images may overlap encoder pretraining. Zero observed errors is not a general
zero-error claim, and these results do not establish webcam accuracy or compost
eligibility. Further development needs varied-camera, varied-background food
examples and confusion controls, followed by another unseen object/source split;
these 31 cases must not be called unseen holdout again after further tuning.

### Reproduce the public comparison

From `backend/`, with the existing models installed:

```sh
python -m evaluation.prepare_organic_sample
PYTHON_DOTENV_DISABLED=1 ML_GLASS_CONTEXT=on python -m evaluation.compare_organic --manifest evaluation/organic-holdout-manifest.json --output evaluation/local/organic-review-results.json
```

Preparation downloads only pinned individual public files, verifies existing files,
and refuses to replace corrupt data. The comparison runs locally, requires frozen
input SHA values, selects original/organic banks explicitly with container prompts
off, verifies availability/provenance, and refuses to overwrite an existing report.
Historical item/glass/container comparison tools explicitly disable the new profile
to prevent shell settings contaminating a replay. Enabling both organic and
container runtime experiments is an unsupported configuration and raises an error.

Latest checks: **644 backend tests passed, 97.62% coverage**; Black passed and
ML/evaluation Pylint scored **10.00/10**. Unit tests validate behavior/integrity;
recognition evidence is the real-model comparison above.

## Webcam framing diagnostic and optional capture patch

A further user-supplied webcam image was evaluated as original bytes against
the original classifier, current default policy, and frozen organic experiment
before any new framing experiment. All returned uncertain; the original model
and both views of each cross-check favored organic but lacked sufficient evidence
under the unchanged gates. This is not a wrong accepted category or a successful
automatic recognition.

To test the framing hypothesis, the same predeclared transformation was applied
to every available private webcam development image, including that new image:
after normal EXIF/RGB decoding, use a centered square with side
`floor(0.8 * min(width, height))`, floor-centered on each axis. The cropped pixels
were encoded losslessly as PNG. No object location, model score, category, or
per-photo coordinate selected the crop, and no thresholds or text banks changed.
Both original and cropped inputs were run through all three systems.

The current policy recovered one previously uncertain glass result without
losing a correct acceptance or adding a wrong acceptance in this small local
comparison. Organic results remained uncertain, including the new input.
The original classifier alone introduced additional wrong acceptances under
cropping. Therefore, a blanket crop is not justified as a generally better
replacement, particularly when the optional cross-check is unavailable.

A separate, single human-selected crop around the new target returned organic
through the current policy's **baseline fallback**. It did not clear both SigLIP
evidence gates. The crop was chosen visually once, not searched by model score.
This diagnostic suggests target prominence is worth testing, but uses human
location information unavailable to the current automatic pipeline. It must not
be reported as success on the original image, an automatic detector, an additional
independent test image, or proof that the model is reliable in varied webcam scenes.

A read-only probe of the existing handheld/context text bank on every organic
webcam development target also found no cases satisfying the unchanged primary
agreement and two-view context gates. This positive-only diagnostic cannot
measure false positives, and no organic context-recovery rule was added.

These inputs share a camera/background and include repeated objects; they are
development diagnostics, not a holdout or a population accuracy estimate. Local
protocols record source hashes, transformation coordinates and complete results.
Private photos, filenames, and detailed per-photo reports remain untracked.

The [optional capture patch](../frontend-webcam-capture.patch), targeting
`feature/full-integration` at `27a30f0`, turns the capture proposal into reviewable
code. Full frame is the default. Users may opt into a visible square area and
reposition the item before capture; the frozen preview is backed by the same
JPEG blob subsequently uploaded after explicit confirmation. This preserves
the existing endpoint, six categories and thresholds. It does not select crops
or frames from model predictions. The diagnostic PNG comparison is not a browser
JPEG benchmark or an end-to-end live-camera test of the patch.

Before rollout, compare original and framed captures with new physical objects
across cameras/backgrounds, include nonorganic and unsupported controls, and
report correct acceptances, wrong acceptances, uncertain outcomes and lost
correct results. Validate missing-model fallback as well as normal operation.
The [capture review guide](../FRONTEND_WEBCAM_CAPTURE.md) documents applying the
candidate and checking coordinate/preview/upload behavior. No automatic crop is
enabled in the deployed classifier by this change.
