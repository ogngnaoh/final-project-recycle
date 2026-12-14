# Final Project

An exercise to put to practice software development teamwork, subsystem communication, containers, deployment, and CI/CD pipelines. See [instructions](./instructions.md) for details.

## Image classification (Person 2)

The backend now includes a local pretrained image classifier and `POST /classify`.
See [ML setup, API contract, tests, model attribution, and team handoff](backend/ML_README.md).
For a step-by-step demonstration with expected results, see the
[5–10 minute meeting walkthrough](backend/ML_README.md#meeting-walkthrough-510-minutes).
The frontend currently uses its existing mock results; connecting classification
to MongoDB recommendations and the UI remains a team integration step.
