# Optional webcam capture patch

`frontend-webcam-capture.patch` is a reviewable frontend proposal based on
`origin/feature/full-integration` at
`27a30f0be34f6640948bf8acec862859c4cc44ec`. It has not been applied to the
project's current frontend or merged. This is an **unvalidated optional framing
workflow**, not a demonstrated accuracy improvement.

## Interaction

- Camera access starts only after **Start Camera**. Full-frame capture is the
  default; **Use optional square framing** is unchecked.
- Optional framing uses a centered square with side
  `max(1, floor(min(videoWidth, videoHeight) * 0.8))`. The visible border and
  canvas capture use the same source-pixel coordinates. The center remains clear.
- **Scan Item** freezes one frame as JPEG at explicit quality `0.92`. The preview
  displays that exact blob. Nothing is uploaded at this point.
- **Retake** discards the preview. **Use Image and Identify** uploads that same
  blob to the existing `/results` endpoint, then opens the existing material
  confirmation/correction flow.
- Buttons prevent duplicate camera requests, captures, and uploads. Invalid
  dimensions or a frame below `HAVE_CURRENT_DATA` are rejected. Capture failures
  permit another capture; upload failures retain the reviewed image for an
  explicit retry or retake.

The patch preserves all six materials, thresholds, model weights, classification
display logic, and recommendation/confirmation handlers. It does not locate
objects, assess sharpness, choose a frame using a model score, or claim that
framing makes a classification correct. Keep the entire item inside the frame
with space around its edges, then verify the predicted material as before.

## Apply for review

From the repository root on a checkout containing the integration frontend:

```sh
git apply --check backend/frontend-webcam-capture.patch
git apply backend/frontend-webcam-capture.patch
```

This adds `frontend/static/js/webcam-capture.js` and updates only the capture
wiring in `scan.js`, the scan markup in `index.html`, and capture styles. The
existing `backend/frontend-confidence-label.patch` may be applied before or
after it; the verification below checks both orders and identical resulting
files. Neither patch is applied by the verification command.

To remove this proposal after review, first run
`git apply --reverse --check backend/frontend-webcam-capture.patch`, then the
same command without `--check`. Do not reverse it over subsequent capture edits
without reviewing the changes.

## Verify without a camera or model

Requires Git, Python, and Node.js 18+. No new package installation is needed.
From `backend/`:

```sh
python -m evaluation.verify_webcam_capture
```

Use `--node /path/to/node` if Node is not on `PATH`. The script extracts the pinned
integration files into temporary directories, checks both patch orders, checks
JavaScript syntax, and runs `tests/webcam_capture.test.cjs`. It never changes the
checkout, opens a camera, sends network requests, or runs a model.

The synthetic tests cover full-frame defaults; matching square coordinates for
wide, portrait, and tiny inputs; camera/frame readiness; duplicate operations;
preview-before-upload; blob reuse; retakes; resource cleanup; and retry behavior
after encoding, preview, HTTP, network, or JSON failures.

Recorded validation: **23 offline tests passed**, both patch application orders
produced identical files, and JavaScript syntax checks passed. A local browser
check with a synthetic 640x480 video and mocked `/results` also verified full-frame
640x480 versus framed 384x384 previews, no upload before confirmation, retake,
disabled controls during a pending request, failure followed by retry of the same
blob, the existing six-material correction selector, and return to the camera.
No real camera permission was requested and no ML inference occurred in that
browser check. Real-device/browser and live-backend testing remains outstanding.

For a browser review, check both framing modes, a complete item near the guide
edges, changing video dimensions, capture/retake, and an intentional upload
failure. Confirm that **Scan Item** creates no `/results` request and repeated
confirmation while a request is pending creates only one. A browser harness or
real-camera review should keep any permission/network stubs outside this patch.
