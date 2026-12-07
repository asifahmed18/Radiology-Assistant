# Deploying RadiologyAssistant to Vercel

## 1. Push the project to GitHub
Create a GitHub repository and upload **all files from this folder**, keeping this structure:

```
index.html
main.py                 <- Vercel entrypoint
pyproject.toml          <- entrypoint = "main:app"
requirements.txt        <- runtime dependencies
.python-version         <- 3.12
api/
  __init__.py
  search.py             <- FastAPI app (`app`)
artifacts/*.json        <- config files used by the API
vercel.json
```

## 2. Environment variables (Vercel dashboard)
Project → **Settings → Environment Variables**. Add:

| Name | Value |
|---|---|
| `SUPABASE_URL` | `https://<your-project>.supabase.co` |
| `SUPABASE_SERVICE_KEY` | your Supabase **service role** key (server-side only) |

They are optional for a first deploy: without them, the API returns built-in demo cases. Never put the service key in `index.html`.

## 3. Import and deploy
Vercel → **Add New… → Project** → select/paste your GitHub repo → **Deploy**.

- Framework preset: **FastAPI / Python** (detected from `pyproject.toml`).
- Build command: leave default. Output directory: leave default.
- Root URL serves `index.html`; `POST /api/search` handles image uploads.

## 4. Verify
- Open the deployment URL — the dashboard should load.
- Click one of the sample cases (CXR1/CXR2/CXR3); results should appear.
- Check `GET /api/search` → `{"status":"ok","service":"RadiologyAssistant API","indexed_cases":7426}`.

## 5. Common errors
- **`PYTHON_ENTRYPOINT_NOT_FOUND`** — ensure `main.py`, `api/__init__.py` and `entrypoint = "main:app"` are all present in the deployed repo.
- **`ModuleNotFoundError: multipart`** — `python-multipart` must be in `requirements.txt` / `pyproject.toml`.
- **500 on `/api/search`** — check that Supabase env vars are valid, or remove them to use fallback cases.
- **Stale page after redeploy** — hard-refresh (`Ctrl+F5`).

## Note on the demo backend
The deployed API currently uses a deterministic placeholder embedding/caption (seeded from the uploaded image) because the trained ONNX weights are generated on Kaggle and are not committed here. To serve the real model, export `best_model.pth` to ONNX and add the `.onnx` file plus real inference code to `api/search.py`.
