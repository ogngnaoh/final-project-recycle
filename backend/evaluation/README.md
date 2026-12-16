# Real-model smoke check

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
