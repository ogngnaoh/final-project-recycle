# EcoSort backend

The Flask API classifies photos and looks up NYC disposal guidance and two reuse ideas in MongoDB. It stores scan details and the user's choice without saving the photo.

## Run the full app

From the repository root, run `docker compose up --build` and open [EcoSort](http://localhost:8080). Compose starts MongoDB, seeds the recommendations and keeps scan history in a named volume. Only the frontend is published to the host. Use `docker compose down` to stop the stack and keep the data.

## Run the backend separately

Use Python 3.13, [uv](https://docs.astral.sh/uv/) and a running MongoDB instance. If you have Docker and need a local database, run this once. After a restart, use `docker start ecosort-mongo`.

```sh
docker run -d --name ecosort-mongo -p 127.0.0.1:27017:27017 -v ecosort-data:/data/db mongo:7.0
```

From the repository root, set up the backend on macOS or Linux.

```sh
cd backend
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

On Windows, use `.\.venv\Scripts\Activate.ps1` to activate and `Copy-Item .env.example .env` to copy the settings in PowerShell. If you already have a virtual environment or `.env`, reuse it.

The defaults in [`.env.example`](.env.example) connect to `mongodb://localhost:27017` (`MONGO_URI`) and use the `ecosort` database (`MONGO_DB`). For another database, change these values in your local `.env`. Keep credentials out of Git.

Run the remaining commands from `backend/` with the environment active.

```sh
python -m ml.download_model
python seed.py
python -m flask --app app run --port 5001
```

The download command verifies or installs both required models in `backend/models/`. The initial download needs internet access. To check inference, run `python -m ml /path/to/photo.jpg` from `backend/`. For custom locations, export `ML_MODEL_PATH` and `ML_ITEM_MODEL_PATH` before downloading and starting Flask. See the [model setup guide](ML_README.md) for details.

The seed script replaces or inserts six records in `recommendations` by category. Rerunning it preserves scan history and overwrites local edits to those six records.

## Try the API

These commands use the standalone backend on port 5001. Run them in a second terminal. In PowerShell, use `curl.exe` for the GET and upload commands.

| Method | Path | Result |
| --- | --- | --- |
| GET | `/health` | Checks MongoDB connectivity. Model loading happens on the first valid upload. |
| POST | `/classify` | Returns the classifier result without querying MongoDB. |
| POST | `/scan` | Adds recommendations and saves an identified scan. |
| PATCH | `/scans/<scan_id>/action` | Records either `Recycled` or `Repurposed`. |
| GET | `/stats` | Returns totals, material counts and the five most recent scans across all users. |

### 1. Check MongoDB and scan a photo

Replace the path with a JPEG, PNG or WebP file up to 8 MiB and 20 megapixels. Both upload endpoints expect the multipart field `image`.

```sh
curl http://127.0.0.1:5001/health
curl -F "image=@/path/to/photo.jpg" http://127.0.0.1:5001/scan
```

Use `status` to decide whether to show recommendations. When `confidence_type` is `image_text_match`, the score describes image and text similarity. It does not measure the probability that the prediction is correct.

- `identified` includes `scan_id`, `item`, `material`, `confidence`, `disposal.bin`, `disposal.instructions` and two `crafts`, each with a `title` and `description`.
- `uncertain` returns HTTP 200 with a reason. Ask for another photo. The backend skips recommendations and saves no scan.

### 2. Record the user's choice

Replace `SCAN_ID` with the ID from the identified scan. Use the exact capitalization shown for each action.

```sh
curl -X PATCH http://127.0.0.1:5001/scans/SCAN_ID/action -H "Content-Type: application/json" -d '{"action":"Recycled"}'
```

In PowerShell, use the following command.

```powershell
Invoke-RestMethod -Method Patch -Uri http://127.0.0.1:5001/scans/SCAN_ID/action -ContentType application/json -Body '{"action":"Recycled"}'
```

Repeating the same choice succeeds. A different choice returns HTTP 409 and preserves the first action.

### 3. Check the dashboard

```sh
curl http://127.0.0.1:5001/stats
```

For example, after one metal scan marked as recycled in a fresh database, expect a response like this.

```json
{
  "scanned": 1,
  "recycled": 1,
  "repurposed": 0,
  "materials": {"Metal": 1},
  "history": [{"item": "Metal item", "material": "Metal", "action": "Recycled"}]
}
```

Scans awaiting a choice appear as `Scanned`. They count toward the total and material breakdown.

## Testing

The unit tests use mocked MongoDB and model predictions. You can run them after installing dependencies, before downloading weights or starting MongoDB.

```sh
python -m pytest --cov=app --cov=ml --cov=seed --cov=recommendations --cov=scans --cov=dashboard --cov-report=term-missing --cov-fail-under=80
```

## Troubleshooting

If a scan returns HTTP 503, check `error.code`.

- `database_unavailable` — verify `MONGO_URI` and `/health`.
- `missing_recommendation` — run `python seed.py` against the same database as Flask.
- `model_unavailable` — run `python -m ml.download_model` and verify both model paths.
