# Final Project

An exercise to put to practice software development teamwork, subsystem communication, containers, deployment, and CI/CD pipelines. See [instructions](./instructions.md) for details.

## Image classification (Xinyu Sun)

The classifier combines MobileNet and SigLIP in one pipeline.
`python -m ml.download_model` sets up both required models. The frontend code,
category keys, and endpoints are unchanged. Its percentage display represents
a raw model score, not measured accuracy or a calibrated probability.
See [ML setup, classification API, and tests](backend/ML_README.md).
