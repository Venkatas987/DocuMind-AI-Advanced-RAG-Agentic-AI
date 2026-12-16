# Free Deployment on Hugging Face Spaces (Docker)

Because Docling + RapidOCR + PyTorch + local `sentence-transformers` require **~2.5–3.5 GB RAM**, free 512 MB tiers (like Render/Fly free 256–512 MB VMs) will run out of memory.

**Hugging Face Spaces (CPU Basic — Free)** provides **2 vCPU and 16 GB RAM** with Docker support, which is enough to run DocuMind AI for free.

## Free-Tier Limits & Guardrails
- **Cold sleep**: Free CPU Basic Spaces sleep after 48 hours of inactivity and wake on the next visit (~20–40s cold start).
- **Gemini API quota**: Add `GEMINI_API_KEY` as a Space Secret (never commit it). Built-in IP rate limiting (`20 uploads/min`, `40 queries/min`) and `MAX_UPLOAD_MB=20` prevent strangers from exhausting your free Gemini quota.
- **Pre-loaded demo**: Visitors can click **Load Sample Multimodal Docs** immediately without uploading large files.

## Steps to Deploy (Docker Space)
1. Create a new Space on https://huggingface.co/spaces -> select **Docker** SDK -> **Blank** -> **CPU basic (free, 16 GB RAM)**.
2. Add `GEMINI_API_KEY` under **Settings -> Variables and secrets**.
3. Use a single-container `Dockerfile` (or `supervisord` / startup script) that runs:
   - `uvicorn app.main:app --host 127.0.0.1 --port 8000` (with `QDRANT_MODE=local`, `QDRANT_PATH=/app/data/qdrant`)
   - `node server.js` on port `7860` (`PORT=7860`, `BACKEND_INTERNAL_URL=http://127.0.0.1:8000`)
4. Push to the Space git remote and open `https://<user>-<space>.hf.space` on your phone to verify.
