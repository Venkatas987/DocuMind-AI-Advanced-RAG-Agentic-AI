#!/bin/sh
set -e

uvicorn app.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cd /app/web
PORT=7860 HOSTNAME=0.0.0.0 BACKEND_INTERNAL_URL=http://127.0.0.1:8000 node server.js &
FRONTEND_PID=$!

wait -n $BACKEND_PID $FRONTEND_PID
exit $?
