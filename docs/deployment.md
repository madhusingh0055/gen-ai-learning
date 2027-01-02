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

## 4. Single-Server Linux VPS Deployment & Rollback
- Install Docker Engine + Compose plugin; enable `ufw` allowing only `22`, `80`, `443` (keep `8000`, `8001`, `8101`, `8102`, `5432`, `6379` private).
- Terminate HTTPS via Caddy/Nginx reverse proxy; store secrets in `/etc/clouddesk/.env` (`chmod 600`).
- Use immutable image tags (`clouddesk-api:<git-sha>`), named volumes for PostgreSQL, and `restart: unless-stopped`.
- **Safe rollback:** Re-deploy the previous immutable image tag (`CLOUDDESK_IMAGE=clouddesk-api:<prev-sha>`), run `/health/ready` + smoke test, and **avoid destructive DB down-migrations** (use expand/contract migrations instead).

## 5. Horizontal Scaling
- API replicas remain stateless; store business records in PostgreSQL (`deployment/persistence/schema.sql`) and task/checkpoint state in shared durable storage before scaling replicas > 1.
- Never share `backend/data/*.json` across multiple concurrent write replicas.
