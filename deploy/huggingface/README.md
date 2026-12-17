# Hugging Face Spaces Deployment Checklist

## Space Configuration Table

| Setting | Value |
|---|---|
| **SDK** | `Docker` (Blank template) |
| **Hardware** | `CPU basic` (Free: **2 vCPU, 16 GB RAM, 50 GB ephemeral disk**) |
| **App Port** | `7860` (`PORT=7860` in `Dockerfile` & `SPACE_README.md`) |
| **Required Secret** | `GEMINI_API_KEY` (Google AI Studio key — **never commit**) |
| **Demo Guardrails** | `ALLOW_PUBLIC_UPLOADS=false`, `GEMINI_DAILY_CAP=300`, per-IP rate limit (`40/min` queries) |
| **Startup Data** | Pre-indexed shareable demo docs copied on boot (falls back to `AUTO_SEED_SAMPLE_DOCS=true` only if missing) |

## Exact Manual Steps

1. Log in to [Hugging Face](https://huggingface.co) and click **Spaces → Create new Space**.
2. Select **Docker** SDK → **Blank** → **CPU basic (free — 16 GB RAM)** → **Public**.
3. Open **Settings → Variables and secrets → New secret**:
   - Name: `GEMINI_API_KEY`
   - Value: your Google AI Studio API key
4. Add your Space remote and push the **`hf-space`** branch:
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-hf-username>/<your-space-name>
   git push hf hf-space:main
   ```
5. Wait for the Docker build to finish, then open `https://<your-hf-username>-<your-space-name>.hf.space` on desktop and mobile.
