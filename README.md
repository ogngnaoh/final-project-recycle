# Final Project

An exercise to put to practice software development teamwork, subsystem communication, containers, deployment, and CI/CD pipelines. See [instructions](./instructions.md) for details.

## Image classification (Person 2)

The backend now includes a local pretrained image classifier and `POST /classify`.
See [ML setup, API contract, tests, model attribution, and team handoff](backend/ML_README.md).
An optional [material classification cross-check](backend/ITEM_REFINEMENT.md) can
correct or recover predictions while retaining the existing six category keys,
broad display names, and routes. Its score semantics and frontend display requirements
are documented in the [ML review and integration guide](backend/ML_REVIEW.md).
The [PR draft](backend/ML_PR_DRAFT.md) summarizes implemented improvements,
validation limits, and proposed frontend/backend handoff work.
For a step-by-step demonstration with expected results, see the
[5–10 minute meeting walkthrough](backend/ML_README.md#meeting-walkthrough-510-minutes).
The backend `/scan` endpoint connects classification to MongoDB recommendations.
The frontend in this branch's base checkout uses mock results. The inspected
`feature/full-integration` branch at `27a30f0` already calls `/classify` and adds
material confirmation; confirmed-material recommendation retrieval remains a
separate integration step.
