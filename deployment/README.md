# CloudDesk Deployment Assets

- **Docker (`docker/`):** `Dockerfile.api`, `Dockerfile.worker`, `.dockerignore` (`python:3.12-slim`, `pip`, non-root `clouddesk` user, no `.env` baked in).
- **Docker Compose (`compose/`):** `compose.local.yml` (backend, ai-api, a2a-billing, a2a-refund + optional `with-postgres` profile) and `compose.production.yml`.
- **Kubernetes (`kubernetes/`):** namespace, configmap, `secret.example.yaml`, API/worker deployments, service, TLS ingress, HPA (2–6 replicas @ 70% CPU), default-deny NetworkPolicy.
- **Scripts (`scripts/`):** `health_check.py`, `migrate.py`, `backup.py`, `restore.py` (with Zip-Slip protection), `smoke_test.py`.
- **CI/CD (`.github/workflows/`):** `ci.yml` (pytest + red-team release gate) and `build.yml` (container builds).

See [docs/deployment.md](../docs/deployment.md), [docs/operations.md](../docs/operations.md), and [docs/disaster_recovery.md](../docs/disaster_recovery.md).
