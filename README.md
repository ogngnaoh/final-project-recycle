# EcoSort

[![Frontend CI/CD](https://github.com/ogngnaoh/final-project-recycle/actions/workflows/frontend.yml/badge.svg?branch=main)](https://github.com/ogngnaoh/final-project-recycle/actions/workflows/frontend.yml)
[![Backend CI/CD](https://github.com/ogngnaoh/final-project-recycle/actions/workflows/backend.yml/badge.svg?branch=main)](https://github.com/ogngnaoh/final-project-recycle/actions/workflows/backend.yml)

**Scan an everyday item, learn how to dispose of it, and discover ways to reuse it.**

EcoSort is a web app that combines image classification with curated NYC-oriented disposal guidance and DIY ideas. Take a photo with your browser's camera to see two cards: **Recycling**, with a disposal bin and preparation instructions, and **Upcycling Ideas**, with two reuse suggestions. Record your choice and view the results on the **My Impact** dashboard.

## Team

| Member | Responsibilities |
| --- | --- |
| [Sarah Toussaint](https://github.com/sarahtoussaint) | Frontend, camera scanning interface, recommendation cards, dashboard, frontend integration, and DigitalOcean deployment. |
| [Xinyu Sun](https://github.com/Sinu112) | Image preprocessing, pretrained ML model integration and classification, ML refinement, model/container compatibility checks, demo item testing, and the main README. |
| [Hoang Ngo](https://github.com/ogngnaoh) | Backend API, MongoDB, recycling and craft recommendations, scan statistics, backend Dockerfile, Docker Compose, frontend/backend CI/CD, and backend documentation. |

Each contributor is responsible for tests for their subsystem.

## How it works

1. Select **Start Camera**, allow camera access, and center one item against a plain background.
2. Select **Scan Item**. The frontend sends the captured image to the backend.
3. The classifier identifies a material, and the backend retrieves disposal guidance and two craft ideas from MongoDB. Uncertain results ask you to take another photo.
4. Select **I Recycled It** or **I Repurposed It** to record your choice.
5. Open **My Impact** to see scan totals, recorded actions, material counts, and recent activity.

The dashboard summarizes all scans in the application's database; it does not separate users into accounts. The app stores scan results and actions, not the uploaded photos.

## Architecture

```mermaid
flowchart LR
    A["Browser camera"] --> B["Flask frontend :5000"]
    B --> C["Flask backend :5001"]
    C --> D["MobileNet + SigLIP 2"]
    C <--> E[("MongoDB :27017")]
```

The project has three containerized subsystems:

| Subsystem | Source | Purpose | Container image |
| --- | --- | --- | --- |
| Frontend | [frontend/](frontend/) | Flask/Jinja pages, JavaScript camera capture, result cards, and dashboard; proxies API requests to the backend. | [hoangvngo/ecosort-frontend](https://hub.docker.com/r/hoangvngo/ecosort-frontend) |
| Backend | [backend/](backend/) | Flask API, ONNX Runtime inference, recommendation lookup, scan storage, and statistics. | [hoangvngo/ecosort-backend](https://hub.docker.com/r/hoangvngo/ecosort-backend) |
| Database | [docker-compose.yml](docker-compose.yml) | MongoDB 7.0 with seeded recommendations and a persistent volume for scan history. | [mongo](https://hub.docker.com/_/mongo) |

Only the frontend is published to the host, at `127.0.0.1:8080`. The backend and MongoDB communicate over the private Compose network.

## Run locally with Docker

Install Git and Docker with the Compose plugin. On macOS and Windows, start Docker Desktop with Linux containers enabled; on Linux, start Docker Engine. No host Python installation or ML API key is required.

Run these commands in Terminal or PowerShell:

```sh
git clone https://github.com/ogngnaoh/final-project-recycle.git
cd final-project-recycle
docker compose up --build -d
docker compose ps
```

Open **[http://localhost:8080](http://localhost:8080)** and allow camera access.

The first build needs internet access to install dependencies and download both verified model files (approximately 195 MB total). The backend image includes the weights, so inference runs locally without a model service. The first scan also includes model loading time.

Compose starts MongoDB, waits for its health check, runs `python seed.py`, and then starts the backend and frontend. No manual database import or `.env` file is needed for this local setup.

Useful commands, run from the repository root:

```sh
docker compose logs -f frontend backend
docker compose exec backend python -m ml.download_model
docker compose down
```

The model command verifies the bundled weights; it is not an inference test. `docker compose down` stops the stack and preserves the `mongo_data` volume.

### Configuration and starter data

| Setting | Local Python default | Docker Compose value |
| --- | --- | --- |
| `BACKEND_URL` | `http://127.0.0.1:5001` | `http://backend:5001` |
| `MONGO_URI` | `mongodb://localhost:27017` | `mongodb://mongodb:27017` |
| `MONGO_DB` | `ecosort` | `ecosort` |
| `ML_MODEL_PATH` | `backend/models/waste-v1.onnx` | `/app/models/waste-v1.onnx` |
| `ML_ITEM_MODEL_PATH` | `backend/models/item-siglip2-fp16.onnx` | `/app/models/item-siglip2-fp16.onnx` |

The model paths are optional overrides. When using them, set them consistently for model download and application startup.

For a backend running directly in Python, copy [backend/.env.example](backend/.env.example) to `backend/.env` and set the database values there. Use `cp backend/.env.example backend/.env` on macOS/Linux or `Copy-Item backend/.env.example backend/.env` in PowerShell. The backend loads this file automatically. Set `BACKEND_URL` in the frontend process environment if the backend runs elsewhere.

[backend/seed.py](backend/seed.py) inserts or replaces six recommendation records: `metal`, `glass`, `paper`, `plastic_bottle`, `plastic_other`, and `organic`. Rerunning the seed preserves scan history but replaces edits to those recommendation records. To reseed a running Compose stack:

```sh
docker compose exec backend python seed.py
```

For development outside Docker, follow the [standalone backend setup](backend/README.md#run-the-backend-separately). In a separate Python 3.13 virtual environment, install `frontend/requirements.txt`, enter `frontend/`, and run `python -m flask --app app run --port 5000`. Open `http://localhost:5000` for that setup.

## Tests

Both custom subsystems enforce **at least 80% coverage** in CI. Unit tests use mocked database/model behavior; they do not establish recognition accuracy.

After building the images, run the following from the repository root. These commands also work in PowerShell:

```sh
docker compose run --rm --no-deps -v ./backend/tests:/app/tests:ro backend python -m pytest -q --cov=app --cov=dashboard --cov=ml --cov=recommendations --cov=scans --cov=seed --cov-report=term-missing --cov-fail-under=80
docker compose run --rm --no-deps frontend python -m pytest -q --cov=app --cov-report=term-missing --cov-fail-under=80
```

Backend tests are mounted because they are not included in its runtime image. The commands override normal startup and do not start MongoDB. Run the two suites separately: both subsystems have a module named `app`.

Before a demo, also scan the actual items on the presentation device, check the recommendation cards, record an action, and confirm that the dashboard updates. This checks the camera, real models, API, and database together.

## CI/CD and DigitalOcean

Separate [frontend](.github/workflows/frontend.yml) and [backend](.github/workflows/backend.yml) GitHub Actions workflows build the Docker images and run coverage checks for pull requests targeting `main` and pushes to `main`. The backend workflow also verifies its bundled model files with networking disabled.

Successful runs on `main` publish each image to Docker Hub with the commit SHA and `latest` tags. Deployment jobs run when the repository variable `DEPLOY_TO_DROPLET` is `true`. Each job updates only its own service on the Droplet using [docker-compose.prod.yml](docker-compose.prod.yml).

### Deployment configuration

Configure the following under the repository's **Settings → Secrets and variables → Actions**:

| Type | Name | Value |
| --- | --- | --- |
| Variable | `DOCKERHUB_USERNAME` | `hoangvngo`, or your own Docker Hub namespace when deploying a fork. |
| Variable | `DEPLOY_TO_DROPLET` | `true` to enable the deployment jobs. |
| Variable | `DO_HOST` | Droplet hostname or IP address. |
| Variable | `DO_USER` | SSH user with permission to run Docker. |
| Secret | `DOCKERHUB_TOKEN` | Docker Hub token with permission to push the two images. |
| Secret | `DO_SSH_KEY` | Private SSH key authorized on the Droplet. |
| Secret | `DO_KNOWN_HOSTS` | Verified SSH known-hosts entry for the Droplet. |

On the Droplet, install Docker/Compose and place the repository at `~/ecosort`, the path used by the workflows:

```sh
git clone https://github.com/ogngnaoh/final-project-recycle.git ~/ecosort
cd ~/ecosort
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.prod.yml pull
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --no-build --wait
```

The root [.env.example](.env.example) supplies `DOCKERHUB_USERNAME=hoangvngo` for the production image names. Change it if using another namespace. Keep credentials in GitHub Actions secrets or private runtime configuration.

Configure the Droplet's HTTPS reverse proxy to forward to `127.0.0.1:8080`. The Compose files bind the frontend to loopback and do not configure a public domain or TLS. Browser camera access requires a [secure context](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia#privacy_and_security): localhost for local development, or HTTPS for the public site.

The initial Compose launch brings up all three services and seeds MongoDB. Subsequent workflow deployments use `--no-deps`, so MongoDB must already be running. When Compose configuration changes, update the checkout on the Droplet as well.

## Classification and limitations

The backend combines a pretrained **MobileNetV2 waste classifier** with a **SigLIP 2** image/text cross-check. Both run through ONNX Runtime. The project integrates pretrained models; it does not train a new model.

- Six material categories drive the stored recommendations. When evidence is insufficient, the API returns `status: "uncertain"`, and the UI asks for another photo.
- The UI does not display a confidence percentage. API scores are model scores or image/text similarity, not calibrated probabilities or measured accuracy.
- Lighting, background, occlusion, and unfamiliar objects can affect results. Material identification alone does not establish that a particular item is recyclable; read the disposal instructions and check item-specific rules.
- `/health` checks database connectivity, not model readiness. A real scan or the classification CLI is needed to verify inference.

See [ML setup, API behavior, model attribution, and limitations](backend/ML_README.md) for the pinned model versions, licenses, preprocessing, and error responses.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Camera does not start | Allow camera permission and use localhost or HTTPS. |
| The app is unavailable | Run `docker compose ps` and `docker compose logs frontend backend mongodb`. |
| A scan fails or returns HTTP 503 | Inspect backend logs. Check MongoDB, bundled model files, and seeded recommendations; see the [backend troubleshooting guide](backend/README.md#troubleshooting). |
| A scan is uncertain | Retake a clear photo of one item against a plain background. |

## Further documentation

- [Backend setup, API endpoints, database behavior, and tests](backend/README.md)
- [ML setup and model attribution](backend/ML_README.md)
- [Recorded ML smoke checks](backend/evaluation/README.md)
- [Course project requirements](instructions.md)

Project code is distributed under [GPL-3.0](LICENSE). Pretrained models retain their upstream licenses, documented in the ML guide.
