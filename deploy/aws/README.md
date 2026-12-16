# Deploying DocuMind AI on AWS EC2 with Docker Compose

This guide deploys **Qdrant**, the **FastAPI + Docling + LangGraph backend**, and the **Next.js React frontend** on a single AWS EC2 instance.

## 1. Recommended EC2 Instance
- **Instance type**: `t3.large` or `t3a.large` (2 vCPU, 8 GB RAM) — recommended for Docling + OCR + cross-encoder reranking.
- **Storage**: 30 GB gp3 EBS volume.
- **OS**: Ubuntu 24.04 LTS.
- **Security Group**:
  - Allow `22` (SSH) from your IP only.
  - Allow `80` / `443` (or `3000` for direct demo) from `0.0.0.0/0`.
  - Keep `6333` (Qdrant) and `8000` (FastAPI internal) closed to public internet if proxied behind Nginx/Caddy.

## 2. Server Setup
```bash
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
sudo usermod -aG docker $USER
# Log out and back in, then clone your repo:
git clone https://github.com/<your-username>/documind-ai.git
cd documind-ai
cp .env.example .env
# Edit .env and set GEMINI_API_KEY and upload/rate limits
```

## 3. Launch Stack
```bash
docker compose up -d --build
docker compose ps
```

## 4. Verify Live Endpoints
- Health check: `curl http://localhost:8000/api/health`
- Web UI: `http://<EC2_PUBLIC_IP>:3000`

## 5. Cost & Abuse Protection
- `MAX_UPLOAD_MB=50` rejects oversized uploads.
- Built-in sliding-window rate limiter caps `/api/documents/upload` and `/api/query` requests per IP.
- Use `GEMINI_MODEL=gemini-3.5-flash-lite` (free tier) and local `EMBEDDING_MODEL=all-MiniLM-L6-v2` embeddings.
