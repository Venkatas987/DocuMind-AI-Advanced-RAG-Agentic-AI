#!/bin/sh
set -e

# Copy pre-indexed shareable demo dataset if runtime storage is empty (avoids Docling on startup)
if [ -d "/app/preindexed_data/storage" ] && [ -z "$(ls -A /app/data/storage 2>/dev/null)" ]; then
  echo "Loading pre-indexed demo dataset into /app/data..."
  cp -r /app/preindexed_data/storage/* /app/data/storage/ 2>/dev/null || true
  cp -r /app/preindexed_data/qdrant/* /app/data/qdrant/ 2>/dev/null || true
fi

uvicorn app.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cd /app/web
PORT=7860 HOSTNAME=0.0.0.0 BACKEND_INTERNAL_URL=http://127.0.0.1:8000 node server.js &
FRONTEND_PID=$!

wait -n $BACKEND_PID $FRONTEND_PID
exit $?
