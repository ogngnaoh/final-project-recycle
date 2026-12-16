# Improve material classification with local cross-checks and glass recovery

**Draft — awaiting teammate webcam testing and integration review.**

## Purpose and relation to my earlier work

This builds on my image-classification API, tests, and documentation merged in
[#4](https://github.com/ogngnaoh/final-project-recycle/pull/4). The current goal is
to reduce confidently wrong material predictions and recover more usable results
on everyday camera images while keeping the existing frontend categories.
This is an incremental extension of the existing classifier; no model was
retrained or fine-tuned.

The original scan persistence and recommendation APIs came from the backend
integration work. This PR extends their prediction metadata and material-specific
guidance. The live camera and material-confirmation interface is in
[#7](https://github.com/ogngnaoh/final-project-recycle/pull/7); it has not been
merged into this branch.

## Implemented in this PR

- **Keep the six-category contract:** `metal`, `glass`, `paper`,
  `plastic_bottle`, `plastic_other`, and `organic`. `uncertain` remains a decision
  status, not another material. The frontend needs no additional material choices.
- **Add an optional local SigLIP 2 cross-check.** It compares the full image and a
  fixed center view, and can correct, recover, or reject the original prediction.
  Material agreement and evidence gates are required; ambiguous subtypes do not
  invalidate a sufficiently supported broad material. Negative/unsupported
  descriptions still compete. The original model and its thresholds remain intact.
- **Improve glass recovery with a restricted context check.** Only uncertain
  primary results whose two views both favor glass enter this check. A separate
  text bank adds general handheld/close-up context to every competing description;
  both views must again favor glass and clear the gates. There are no per-photo
  exceptions. Existing accepted results and other primary material winners bypass
  this step. The two banks share an encoder, so their evidence is correlated.
- **Add an opt-in container-description experiment, off by default.** A separate,
  checksum-verified text bank makes four existing plastic/metal descriptions more
  explicit about material, keeping all other vectors, category keys, unsupported
  competitors, and gates unchanged. It uses the same local encoder. Development
  checks recovered a few uncertain results, but the frozen independent comparison
  showed no additional broad-material gain; it did not meet the predeclared
  promotion criterion. `ML_CONTAINER_PROMPTS=on` is for teammate comparison, not
  a validated improvement enabled by default.
- **Add an opt-in organic-description experiment and independent public testing.**
  The existing food description now has a separate experimental variant covering
  whole fruit/vegetables, leftovers and scraps. It changes one text vector, keeps
  all competing descriptions and gates, and uses the existing encoder. It does
  not add frontend classes or retrain model weights. Development checks did not
  recover additional organic results, so `ML_ORGANIC_PROMPTS` remains off by
  default. Public sources, labels and hashes were frozen before inference;
  real-waste and controlled-background produce are reported separately.
- **Keep useful detail in the backend.** Reliably recognized plastic bags/film
  return `plastic_other`, with a validated subtype selecting film-specific advice.
  Paper/glass guidance distinguishes material recognition from recycling
  eligibility. Unsupported composite packaging can still require manual handling.
- **Make decisions reviewable and deployment failures visible.** Preserve the
  baseline prediction, model versions, and decision evidence; validate downloaded
  artifacts; add reproducible evaluations and a strict real-model check. Missing
  optional weights preserve the baseline with availability metadata. Cross-check
  scores are similarity scores, not calibrated probabilities of being correct.

## Frontend/backend handoff — proposed, not implemented here

Reuse the existing confirmation interface. An uncertain result should offer a
useful next action without being presented as a successful automatic recognition:

| Evidence available | Proposed presentation |
| --- | --- |
| One plausible material, insufficient for automatic acceptance | “Possible material: Glass — please confirm.” |
| Two credible competing materials | Offer up to two candidates and the existing material selector. |
| Very weak evidence, unsupported item, or unavailable model | Manual selection, “Not sure,” or retake; do not force a suggested material. |

The backend should produce filtered display candidates under a separately agreed
response field. **Do not expose `decision.suggested_category` directly as a vetted
suggestion:** it is diagnostic evidence and may conflict with other views or the
final decision. Candidate filtering and this response contract remain follow-up
work; they are not available simply by deploying this PR.

Keep `status: uncertain` and `category: null` for uncertain model outputs. Record
the user's explicit choice separately as the confirmed material and its source.
Use that confirmed material to save the scan and retrieve recommendations. Preserve
a verified subtype only when it remains compatible with the confirmed material;
discard it after a material correction. Never treat a client-supplied or uncertain
subtype as verified model evidence. Let users correct any suggestion or choose
“Not sure”; avoid a preselected confirmation that silently accepts the guess.

Current `/scan` behavior still saves identified results and does not save uncertain
ones. The confirmed-material endpoint and connection to the confirmation UI need
backend/frontend integration. Recycled/repurposed actions, duplicate protection,
and impact statistics belong to the separate backend work and are outside this
PR. Coordinate with those branches before wiring the complete flow.

For score display, prefer the provided `confidence_label` instead of turning a
similarity score into a confidence percentage. The optional
[frontend display patch](frontend-confidence-label.patch) targets integration
commit `27a30f0`; it passed syntax and DOM-stub checks but is not applied or
browser-tested on that branch.

Suggested small camera improvements are a single-object framing guide, a preview
of the actual captured image with retake, and waiting for valid video dimensions
and a stable frame. Low light, glare, and motion prompts should help users rather
than hard-reject transparent glass. These capture changes are proposals, not
validated accuracy improvements. Suggested interface wording:

> Keep one item fully visible in good light. Reflections, occlusion, and busy
> backgrounds can reduce recognition reliability. Please confirm the material.

An optional [webcam capture patch](frontend-webcam-capture.patch) now makes part
of this proposal concrete for integration review: full-frame capture stays the
default, users can opt into a visible square framing area, and a frozen preview
lets them retake or explicitly submit the exact captured image. It targets
integration commit `27a30f0` and is not applied to that branch. See the
[capture review guide](FRONTEND_WEBCAM_CAPTURE.md) for application and validation.
Its 23 offline tests and a browser check with synthetic video/mocked responses
passed; real-camera and live-backend integration testing is still pending.
It does not implement automatic object detection, stable-frame selection, or
filtered material suggestions, and is not a validated webcam accuracy fix.

Track automatic recognition accuracy/coverage separately from completion after
manual confirmation. This confirmation design improves usability; it does not
by itself improve model accuracy or prove a correct recycling decision.

## Validation and current limitations

Initial testing provides the following observations:

- Limited local development checks recovered some previously uncertain glass
  predictions.
- The evaluated public holdout retained the prior cross-check decisions and did
  not demonstrate additional glass recovery.
- Regression checks preserved prior outcomes. Individual samples still show
  misclassification or uncertainty and require further validation. No thresholds
  or labels were changed to make these samples pass.

- A new public plastic/metal sample was selected and source-checked independently
  of model predictions. The existing and candidate description banks produced the
  same broad-material decisions. No new errors were observed, but there were also
  no additional correct recoveries; issues with individual development samples
  remain unresolved.
  All available cases and source-access/integrity exclusions are retained in the
  [container evaluation](evaluation/README.md#plasticmetal-container-description-experiment-default-off).
- The organic experiment recovered some uncertain results on the new public
  sample by preserving already-correct original-model predictions. These gains
  were limited to controlled-background produce; there was no gain on the
  real-waste group or prior webcam organic development inputs. No additional
  wrong acceptances or loss of currently correct results were observed in this
  small public comparison. The candidate did not meet its promotion criteria
  and remains disabled by default. See the
  [organic evaluation](evaluation/README.md#organic-description-experiment-default-off).
- Follow-up webcam diagnostics found that a fixed framing change helped an
  individual material case but did not recover organic results. A separate
  human-selected target crop did recover one organic result through the original
  model's fallback path. This supports testing user-controlled framing; it does
  not establish an automatic localization method or general accuracy gain.
  Full-frame input remains the default. See the
  [capture diagnostic](evaluation/README.md#webcam-framing-diagnostic-and-optional-capture-patch).

These observations come from small samples with limited coverage. Development
images include repeated objects and shared surroundings. Earlier public checks
used annotated crops; the new organic check uses source images from RealWaste
and Fruits-360. None is a validation of the teammate's live webcam environment.
These results do not establish general accuracy, zero-error performance, or that
the webcam recognition problem is resolved. Broader testing with unseen objects,
different cameras, and varied environments is still needed. Detailed methods and
results remain available in the [evaluation report](evaluation/README.md).

Recorded checks: **644 backend tests passed, 97.62% coverage**, Black passed, and
ML/evaluation Pylint scored 10.00/10. Real-model `/classify` and `/scan` checks
verified accepted and uncertain paths with an in-memory database. Unit tests verify
behavior, not recognition accuracy. The deployed database and teammate's browser
flow still need testing.

## Run and review

For a checkout that does not already have this local branch:

```sh
git fetch origin
git switch --track origin/feature/ml-item-refinement
```

Use Python 3.12 and install `backend/requirements-dev.txt` in a virtual environment.
From `backend/`:

```sh
python -m ml.download_model
python -m ml.download_items
ML_ITEM_REFINEMENT=auto python -m ml --require-refinement /absolute/path/to/photo.jpg
python -m flask --app app run --port 5001
```

For recommendation/scan testing, configure MongoDB and run `python seed.py` to
update the existing six recommendation records. `/classify` can run without a
database. `/health` checks the database, not ML readiness. The original and context
text banks and downloaded model weights must be present in the backend runtime; the
frontend Dockerfile does not install them. The CLI does not load `.env` itself.

The new container profile is disabled by default. To compare it on the same photo:

```sh
ML_ITEM_REFINEMENT=auto ML_CONTAINER_PROMPTS=on python -m ml --require-refinement /absolute/path/to/photo.jpg
```

For the separate organic experiment on the same photo:

```sh
ML_ITEM_REFINEMENT=auto ML_CONTAINER_PROMPTS=off ML_ORGANIC_PROMPTS=on python -m ml --require-refinement /absolute/path/to/photo.jpg
```

Both experimental profiles default off. Include the respective committed
`container_text_embeddings.npz` or `organic_text_embeddings.npz` when enabling
one; do not enable both together. Use `ML_CONTAINER_PROMPTS=off` and
`ML_ORGANIC_PROMPTS=off` for the existing description bank.
Set `ML_GLASS_CONTEXT=off` to compare the prior cross-check behavior, or
`ML_ITEM_REFINEMENT=off` to compare the original classifier. Full test commands and
availability-check caveats are in [ML_REVIEW.md](ML_REVIEW.md).

Before marking ready for review/merge:

- [ ] Test unseen physical objects across different webcams, backgrounds, lighting,
  and angles; include glass/plastic confusion and ordinary paper/organic cases.
- [ ] Record wrong acceptances and uncertain outcomes as well as successes; measure
  latency and assess whether recovered recognition is worth the additional cost.
- [ ] Check accepted, uncertain, corrected, and missing-model responses in the
  integration frontend with the correct score label.
- [ ] Agree on the candidate/confirmed-material contract, then verify saving,
  recommendation routing, and subtype clearing with the actual database.

Please keep this PR in draft while that testing and integration feedback are pending.
