# Free Deployment on Hugging Face Spaces (Docker)

Docling + RapidOCR + PyTorch + local `sentence-transformers` + FlashRank require **~2.5–3.5 GB RAM**, so 256–512 MB free tiers (Render/Fly free VMs) will run out of memory.

## Verified Hugging Face Spaces Free Tier Specs (`CPU Basic`)
From Hugging Face Spaces pricing/hardware documentation:
- **Price:** Free (`$0/hour`)
- **CPU:** **2 vCPU**
- **RAM:** **16 GB RAM**
- **Disk:** **50 GB ephemeral disk** (wiped on Space rebuild, factory reset, or sleep/restart)
- **Sleep limit:** Free CPU Basic Spaces **automatically go to sleep after inactivity** and wake on the next visitor request (~20–40s cold start).

## Guardrails Built Into `deploy/huggingface/Dockerfile`
Because disk is ephemeral on free Spaces and Gemini free-tier quota is **500 requests/day**:
- `AUTO_SEED_SAMPLE_DOCS=true`: Automatically pre-loads and indexes the sample multimodal documents on startup whenever storage is empty after a restart.
- `ALLOW_PUBLIC_UPLOADS=false`: Sample-documents-only by default so strangers cannot upload huge files or exhaust RAM/Gemini quota.
- `MAX_UPLOAD_MB=10` & sliding-window IP rate limits (`20 uploads/min`, `40 queries/min`).

## Exact Manual Steps You Must Do Yourself
1. **Log in to Hugging Face** at https://huggingface.co and click **Spaces → Create new Space**.
2. Choose **Docker** SDK → **Blank** template → **CPU basic (free — 2 vCPU, 16 GB RAM, 50 GB disk)** → **Public**.
3. Go to your Space **Settings → Variables and secrets → New secret**:
   - Name: `GEMINI_API_KEY`
   - Value: your Google AI Studio API key (never commit it to Git).
4. Push this repository to your Space remote (using `deploy/huggingface/Dockerfile` as the Space `Dockerfile`):
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-hf-username>/<your-space-name>
   git push hf main
   ```
5. Open `https://<your-hf-username>-<your-space-name>.hf.space` on your desktop and phone to verify the pre-loaded sample documents, Q&A, citations, and `"I don't know"` responses.
