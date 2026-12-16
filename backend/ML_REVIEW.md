# ML review and integration checklist

This change adds an optional local category cross-check to the existing material
classifier. It can correct an incorrect category, recover an uncertain result,
or abstain on disagreement. The original model and its 0.70/0.15 gates remain
available. No training or fine-tuning has been performed.

The current scope is accuracy on the existing **six broad material categories**.
Top-level `item` uses the original broad display names. The frontend can ignore
`item_type` and other diagnostic details. No new category or selector is needed.
The backend now recognizes bags/film as `plastic_other` and selects dedicated
film guidance when the subtype is reliable. Generic other-plastic guidance
distinguishes rigid items from flexible film. This changes material mapping and
recommendation routing; that film update did not change weights, prompts, or
confidence thresholds. The v3 policy also added support for other paper/glass
objects, with conditional guidance and a guard against weak expanded matches
restoring confident baseline errors.

Current policy `siglip_two_view_v4_contextual_glass` retains that primary policy
and its original text bank. Only primary `uncertain` results with glass winning
both views can attempt a separate context bank. It applies the original two
templates plus `a person holding {}.` and `a close-up photo of {}.` to all 27
descriptions, including negative competitors. Both context views must also favor
glass and independently clear the unchanged 0.12 similarity / 0.02 margin gates.
Previously accepted results and non-glass primary winners bypass this step.
The same encoder supplies both banks' evidence; they are correlated, and the
unchanged gate values do not imply unchanged calibration. This adds no frontend
category and does not establish recycling eligibility.

## Container experiment status

A new container text profile is available only with `ML_CONTAINER_PROMPTS=on`;
it is **off by default**. It changes four descriptions, keeps the remaining 23
vectors and all material gates, and records bank provenance in the decision.
The predeclared independent plastic/metal comparison found the same broad decisions
with both banks, so the candidate failed its improvement/promotion criterion.
Misclassification on individual samples remains unresolved. This is an experiment for
comparison, not a demonstrated new accuracy gain. See the
[container report](evaluation/README.md#plasticmetal-container-description-experiment-default-off).

Explicit comparison from `backend/`:

```sh
ML_GLASS_CONTEXT=on python -m evaluation.compare_materials --manifest evaluation/plastic-metal-holdout-manifest.json --output evaluation/local/container-review-results.json
```

The tool verifies input SHA values and actual bank availability before counting results. Include the
new `container_text_embeddings.npz` if enabling this profile. Rebuild it with `--profile containers` using the
verified source artifacts described in [artifact provenance](ml/data/README.md).

## Organic experiment status

`ML_ORGANIC_PROMPTS=on` enables a separate experimental text bank; it is **off by
default**. Only the existing food descriptor expands to cover whole fruit or
vegetables, leftovers and food scraps. All other 26 vectors, the six material
keys, both model weights, thresholds and glass policy remain unchanged. This is
a text-description experiment, not training or fine-tuning.

Two predefined variants produced no additional correct organic acceptances on
the already-seen development regression, so neither passed the development gate.
The simpler variant was frozen for an exploratory public comparison, not promoted
as a webcam fix. It restored some already-correct baseline organic predictions
on controlled-background produce, with no gains in the real-waste group or prior
webcam organic inputs. The promotion criteria were not met, so default stays off.
See the [organic evaluation](evaluation/README.md#organic-description-experiment-default-off)
for the independent source groups, all outcomes and limitations.

After obtaining the pinned public images using the preparation command:

```sh
python -m evaluation.prepare_organic_sample
ML_GLASS_CONTEXT=on python -m evaluation.compare_organic --manifest evaluation/organic-holdout-manifest.json --output evaluation/local/organic-review-results.json
```

For a single photo, use `ML_ITEM_REFINEMENT=auto ML_CONTAINER_PROMPTS=off
ML_ORGANIC_PROMPTS=on python -m ml --require-refinement /absolute/path/to/photo.jpg`
on one shell line. Ship `organic_text_embeddings.npz` when enabling this profile.
Use `ML_ORGANIC_PROMPTS=off` to return to the current bank. Enabling both organic
and container experiments raises a configuration error; their combined behavior
has not been evaluated. The comparison tool selects its two banks explicitly and
checks frozen image hashes, model availability and bank identity.

## What to review

1. `ml/adjudication.py`: full-frame and 85% center-view decisions; correction,
   recovery, rejection, and fallback paths. Check the restricted glass-context
   entry gate, unchanged primary responses, and preservation of both banks'
   evidence. Both crops and prompt banks are correlated evidence.
2. `ml/item_model.py`, `ml/item_catalog.py`, and `ml/data/README.md`: pinned model,
   matching primary/context embeddings, label mapping, and score provenance.
   The context NPZ hash and bank ID must match `ml/item_catalog.py`.
3. `ml/classifier.py` and `scans.py`: existing routes/category keys, the preserved
   `baseline`, and saved prediction provenance. `item` stays a broad category
   display name. `recommendations.py` and `seed.py` keep six records and add a
   nested film override selected by the accepted subtype.
4. `evaluation/README.md`: measured outcomes, uncertainty, and limitations.
5. `tests/test_ml_adjudication.py`, `tests/test_scans.py`, and
   `tests/test_ml_cli_review.py`: decision behavior, persistence, and explicit
   detection of a missing or disabled second model and an unavailable attempted
   context recovery.

## Reproduce locally

Use Python 3.12. From the repository root, create or activate your existing
virtual environment and install `backend/requirements-dev.txt`. Then, from
`backend/`, using that environment's Python:

```sh
python -m ml.download_model
python -m ml.download_items
python seed.py
ML_ITEM_REFINEMENT=auto python -m ml --require-refinement /absolute/path/to/photo.jpg
```

Run `seed.py` against the configured deployment database before serving this
version's scan recommendations. It updates the existing six records, including
generic soft/rigid-plastic guidance and the film override. Without reseeding, a
known film scan returns missing guidance instead of rigid-plastic instructions,
and a scan without a subtype can still retrieve old generic guidance. `/classify`
does not need a database and can still identify the material. The same reseed
installs conditional paper/glass guidance; older defaults are not this version's
full recommendation behavior.

The last command performs real inference through both models and fails if the
second stage is disabled, its artifacts do not validate, or inference is
unavailable. A valid `uncertain` or weak-evidence `fallback` result still passes
the availability check: this checks that the model ran, not that it recognized
the object. An attempted but unavailable context inference also fails the strict
check. Ineligible images do not load the context bank; success on one such image
does not establish that the auxiliary artifact is present. Without the flag, the
original CLI and optional-model fallback
behavior are preserved. The standalone CLI does not load `.env` automatically.
The backend `/health` checks database availability; it is not an ML readiness
check. The existing frontend Dockerfile does not install the backend models.

For the v3 primary behavior on the same JPEG/PNG/WebP, disable only context:

```sh
ML_ITEM_REFINEMENT=auto ML_GLASS_CONTEXT=off python -m ml --require-refinement /absolute/path/to/photo.jpg
```

This preserves the category cross-check and skips the auxiliary bank; policy
metadata still identifies the v4 implementation. For the original broad baseline:

```sh
ML_ITEM_REFINEMENT=off python -m ml /absolute/path/to/photo.jpg
```

Replay the 22 public photos using the current film-aware material mapping:

```sh
python -m evaluation.prepare_item_sample --manifest evaluation/plastic-film-regression-manifest.json
python -m evaluation.compare_items --manifest evaluation/plastic-film-regression-manifest.json --split test --output evaluation/local/review-results.json
```

Preparation downloads public photos; model inference runs locally. The comparison
also fails if the optional model is unavailable. Personal phone/webcam photos
remain private and are not required to reproduce this public comparison.
The comparison rejects unavailable attempted context inference as well. Include
the original and context NPZ files for default behavior, plus the optional
container or organic NPZ when enabling the respective experiment; rebuild the auxiliary bank with the
embedding builder's `--profile context` and a verified `--source-dir`. See
[artifact provenance and complete commands](ml/data/README.md).
The original frozen `webcam-holdout-*` reports remain historical evidence; a run
of the current policy is a regression replay, not a new held-out evaluation.

Run the backend checks:

```sh
python -m pytest tests --cov=ml --cov=app --cov=scans --cov=recommendations --cov=seed --cov=evaluation.compare_items --cov=evaluation.prepare_item_sample --cov=evaluation.compare_glass --cov=evaluation.compare_materials --cov=evaluation.compare_organic --cov=evaluation.prepare_organic_sample --cov-report=term-missing --cov-fail-under=80
python -m black --check ml evaluation/compare_items.py evaluation/prepare_item_sample.py evaluation/compare_glass.py evaluation/compare_materials.py evaluation/compare_organic.py evaluation/prepare_organic_sample.py tests
```

Unit tests deliberately use injected models and do not measure recognition
accuracy. They must not replace the real-model command above. The current
repository workflow does not run these ML tests automatically; CI integration
can reuse these commands.

Recorded before the v4 context addition on 2026-12-15:
**375 backend tests passed, 92.00% coverage**, Black passed,
and ML/evaluation Pylint scored 10.00/10. The CLI was additionally exercised with
real models for installed, missing, and disabled refinement, plus normal fallback
without the strict flag. Only the installed strict check succeeded; the two
strict failure cases exited 1 and the ordinary fallback remained available.

## Frontend integration acceptance

The inspected integration branch is `feature/full-integration` at `27a30f0`.
Its live `/classify` call and user confirmation flow are already implemented.
The frontend in this ML branch's base checkout still uses mock responses.

A separate [webcam capture patch](frontend-webcam-capture.patch) is now available
for that integration revision; it is not applied to the branch. Full frame stays
the default, with optional visible square framing and a frozen image preview
before submission. It leaves the endpoint, model policy and material confirmation
contract intact. See [capture review and validation](FRONTEND_WEBCAM_CAPTURE.md).
This is an interaction candidate, not a validated recognition improvement:
uniform framing recovered an individual glass case in local development but no
organic cases, while a human-located target crop recovered one organic baseline
prediction. No automatic locator or per-photo model rule was added.

- Prefer `confidence_label` when present. Accepted cross-check scores are SigLIP
  image/text match scores, not measured accuracy and not comparable to the old
  softmax percentages. The minimal [display patch](frontend-confidence-label.patch)
  covers both confirmation and result displays. Patch application, JavaScript
  syntax, and six DOM-stub display checks passed against `27a30f0`; it is not yet
  applied to that branch or browser-tested. No new categories or screens are needed.
- For `status: uncertain`, retain manual confirmation or retake. The suggestion
  under `decision` is diagnostic, not a confirmed category. Do not use it to
  save a scan or fetch material-specific recommendations automatically.
- Check an accepted category, an uncertain object, and a manual correction in
  the browser. The confirmed-material endpoint must use the user's selection.
- Preserve a verified subtype server-side when confirming its predicted
  category. Discard subtype evidence after changing the material; an independent
  manual choice of `plastic_other` gets generic conditional guidance. Do not
  accept a client-supplied subtype as verified model evidence.
- Keep the six category keys unchanged for this change. Beverage cartons remain
  unsupported until the team adds the category and appropriate guidance together.
- Check model installation in the actual backend runtime. Missing optional
  weights preserve the original response with `decision.status: unavailable`;
  this is graceful fallback, not successful cross-check deployment. A failed
  context attempt instead preserves the primary decision and records
  `decision.contextual_glass.status: unavailable`. Context recoveries identify
  their bank and use its scores; the original primary decision remains in
  `decision.contextual_glass.primary_decision`.

The confirmed-material save flow, recycled/repurposed actions, and impact
statistics remain the backend integration owner's work. Coordinate with the
separate action/statistics branches before frontend integration. This ML change
does not implement those endpoints or bypass frontend confirmation.

## Evidence to include in the PR

Current v4 glass results: on the 14 already-seen webcam development frames,
correct automatic materials increased **6 to 8**, errors stayed **0**, and
uncertain fell **8 to 6**. Glass acceptance improved **2 / 6 to 4 / 6 frames**;
these include repeated physical objects and are not independent validation.
On the new, preselected 35-photo public holdout, both the prior policy and v4
returned **21 correct / 0 incorrect / 14 uncertain**, including **4 / 5 glass
bottles**. Only one plastic photo entered the auxiliary path, and was rejected.
There were no recoveries in that holdout, so it shows no observed regression,
not independently demonstrated glass improvement. Two webcam glass frames and
many other supported targets remain unresolved. See the final section of
[evaluation/README.md](evaluation/README.md) for selection limitations and raw
outputs.

Current verification: **461 backend tests passed, 96.87% coverage** with
the command above. Real-model checks
verified the two recovered glass scans and one uncertain scan through both
`/classify` and `/scan`, with an in-memory database. Reproduce the new public
comparison with:

```sh
python -m evaluation.prepare_item_sample --manifest evaluation/glass-holdout-manifest.json
python -m evaluation.compare_glass --manifest evaluation/glass-holdout-manifest.json --split test --output evaluation/local/glass-review-results.json
```

The following earlier rounds are historical evidence, not additional fresh tests.

The measurements below record earlier v2/v3 stages, before v4 context recovery.
They are historical results, not measurements of the current context policy.
Use the [evaluation report](evaluation/README.md) for separately recorded runs;
do not treat a replay of these development examples as fresh held-out evidence.

Before the film-policy update, the frozen public sample had 22 photos (18 supported, 4 unsupported): correct
automatic classifications increased **6 to 10**, incorrect automatic
classifications fell **9 to 0**, and uncertain results increased **7 to 12**.
Nine supported objects received correct subtypes. This small crop-based sample
does not establish zero real-world error or resolve overall uncertainty.

On four actual webcam photos, the full-frame original model correctly accepted
one of the three supported objects; v2 accepted two. Both returned two uncertain
results overall, and v2 withheld recommendations for the unsupported target.
Framing experiments had mixed outcomes: some recoveries and a lost correct acceptance.
They are diagnostics, not a validated camera change or an independent benchmark.

Before the film-policy update, in the next five-photo webcam group, **all five original frames remained
uncertain**. V2 suppressed confident baseline material mistakes. Neither version
correctly accepted any of the three targets then within the supported contract;
the other two were outside that version's curated mapping.
This result must accompany the earlier successes: the change
is suitable for experimental review, **not a claim that the teammate's webcam
problem is fixed**. See the final section of the evaluation report.

After the user-authorized film mapping update, one uncertain webcam result became
a correct acceptance; the other eight frames retained their previous
status/category/subtype. In the 22-photo public
regression, only the carrier bag changes from uncertain to correct acceptance:
**11 correct, zero incorrect, 11 uncertain**, compared with **10 / 0 / 12** for
the prior policy. The revised manifest treats bags as supported (19 supported,
three unsupported). This is a replay of seen photos, not independent validation.
At that stage, substantial uncertainty remained unresolved.

Real-model checks of the recovered result returned HTTP 200 from both
`/classify` and `/scan`. The scan returned the verified subtype's guidance and
two suitable reuse ideas, and stored its metadata. These checks used an in-memory
database; a
deployed database and the teammate's frontend have not been tested for this
update. Missing film guidance returned HTTP 503 without an extra stored scan.

The next five common-object webcam frames exposed a material-scope mapping veto.
After the v3 paper/glass scope fix, **2 / 5 were correctly accepted, 0 were wrongly
accepted, and 3 remained uncertain**. Replaying the earlier groups recovered
one additional material prediction while the weak-evidence guard prevented
previous confident errors from returning. Public regression status/category/subtype outcomes
were unchanged (11 / 0 / 11). That stage did not resolve common webcam recognition.

Full evidence and current test totals are in [ITEM_REFINEMENT.md](ITEM_REFINEMENT.md)
and the [evaluation report](evaluation/README.md). Report these limitations with
the improvements. Keep weights, private photos, and local outputs out of Git;
include the small bundled `ml/data/item_text_embeddings.npz` and
`ml/data/material_context_embeddings.npz` with their provenance.

## PR draft and proposed interaction contract

Use [ML_PR_DRAFT.md](ML_PR_DRAFT.md) for the current PR description. It separates
implemented ML changes from the proposed uncertain-candidate confirmation and
camera UX work, and summarizes evaluation without listing individual images.

The proposed display-candidate field is not implemented. Do not expose the raw
`decision.suggested_category` as a vetted UI candidate, change an uncertain result
to identified, or save it without explicit material confirmation. Candidate
filtering, the confirmed-material endpoint, and frontend wiring need separate
integration work. Automatic accuracy/coverage and completion after manual
confirmation must be measured separately.

Latest container-experiment checks on 2026-12-15: **536 tests passed, 97.23% coverage**;
Black passed and ML/evaluation Pylint scored 10.00/10. These are behavior/integrity
checks, not model-accuracy estimates.

Latest organic-experiment checks on 2026-12-15 EST: **644 tests passed, 97.62%
coverage**; Black passed and ML/evaluation Pylint scored 10.00/10. The real-model
comparison evaluated all 31 available public cases with no changes to frozen
artifacts or labels; it did not meet the candidate's promotion criteria.
