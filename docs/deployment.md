# CloudDesk Deployment Guide

## 1. Local Deployment Readiness Summary
- **Entrypoints:** `backend/main.py` (`8000`), `ai_service/main.py` (`8001`), `mcp_service/servers/*.py`, `a2a_service/billing/server.py` (`8101`), `a2a_service/refund/server.py` (`8102`).
- **Persistence today:** JSON files under `backend/data/` (customers, payments, refunds, tickets); SQLite for LangGraph checkpoints, A2A tasks, and context offloading; local Qdrant storage (`qdrant_data/`).
- **Secrets:** Loaded from env (`.env.example` provides placeholders only).
- **Local CLI note:** Docker, `kubectl`, and Helm are **not installed** in the current Windows dev sandbox; manifests and YAML files are validated statically with `pyyaml`.

## 2. Running Locally with Docker Compose
```bash
docker compose -f deployment/compose/compose.local.yml up --build
# Optional PostgreSQL profile:
docker compose -f deployment/compose/compose.local.yml --profile with-postgres up --build
```

## 3. Deploying to Kubernetes
```bash
kubectl apply -f deployment/kubernetes/namespace.yaml
kubectl apply -f deployment/kubernetes/configmap.yaml
# Provision real Secret via SealedSecrets / External Secrets Operator before:
kubectl apply -f deployment/kubernetes/api-deployment.yaml
kubectl apply -f deployment/kubernetes/api-service.yaml
kubectl apply -f deployment/kubernetes/worker-deployment.yaml
kubectl apply -f deployment/kubernetes/hpa.yaml
kubectl apply -f deployment/kubernetes/network-policy.yaml
```
