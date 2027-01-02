# Session 36 — Production-Style Deployment, Docker, Compose, Kubernetes & CI/CD

*(Git commit: Session 37)*

## Objective

Extend the CloudDesk AI Customer Support Platform with containerization, local & production-style Compose files, Kubernetes manifests, GitHub Actions CI/CD workflows, environment validation, ops scripts (`health_check`, `migrate`, `backup`, `restore`, `smoke_test`), and deployment/operations/DR documentation — preserving all existing services and without `uv`.

---

## Initial Deployment Readiness Assessment
- **Entrypoints:** `backend/main.py` (`8000`), `ai_service/main.py` (`8001`), `mcp_service/servers/*.py`, `a2a_service/billing/server.py` (`8101`), `a2a_service/refund/server.py` (`8102`).
- **Business data:** JSON files (`customers.json=10`, `payments.json=30`, `refunds.json=5`, `tickets.json=10`).
- **Installed CLIs on this dev host:** `git: true`, **`docker: false`, `kubectl: false`, `helm: false`**.

---

## What Was Built
- **Docker (`deployment/docker/`):** `Dockerfile.api`, `Dockerfile.worker`, `.dockerignore` (`python:3.12-slim`, `pip`, non-root `clouddesk` user, `SIGTERM`, `HEALTHCHECK`, no `.env` baked in).
- **Compose (`deployment/compose/`):** `compose.local.yml` (backend, ai-api, a2a-billing, a2a-refund + optional `with-postgres` profile), `compose.production.yml` (`read_only`, `no-new-privileges`, resource limits).
- **Kubernetes (`deployment/kubernetes/`):** `namespace.yaml`, `configmap.yaml`, `secret.example.yaml`, `api-deployment.yaml`, `api-service.yaml`, `worker-deployment.yaml`, `ingress.yaml`, `hpa.yaml`, `network-policy.yaml`.
- **CI/CD (`.github/workflows/`):** `ci.yml` (deterministic pytest + red-team release gate), `build.yml` (container image builds).
- **Config & Ops (`deployment/`):** `config.py` (dev/testing/staging/production validator), `scripts/{health_check,migrate,backup,restore,smoke_test}.py` (Zip-Slip protected restore), `README.md`.
- **Docs:** [docs/deployment.md](docs/deployment.md), [docs/operations.md](docs/operations.md), [docs/disaster_recovery.md](docs/disaster_recovery.md).

---

## Actual Verification Results
- **YAML validation (`pyyaml`):** **13/13** files parsed cleanly (Compose, Kubernetes, GitHub Actions).
- **`smoke_test.py`:** `ok: True`, `customers=10`, `payments=30`, `refunds=5`, `tickets=10`.
- **Backup & restore round-trip:** **4 files** archived and restored cleanly; Zip-Slip attack (`../escape.txt`) **blocked (`True`)**.
- **Honest limitation:** `docker build` / `compose up` / `kubectl apply` were **not executed** locally because Docker and `kubectl` are not installed on this Windows host.
