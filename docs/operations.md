# CloudDesk Operations Runbook

## Health & Smoke Checks
```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m deployment.scripts.smoke_test
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m deployment.scripts.health_check
```

## Observability Signals
- Structured logs across `mcp_service`, `a2a_service`, `security`, and `context_engineering` with secret redaction.
- Readiness/liveness probes target `/health` on ports `8000`, `8001`, `8101`, and `8102`.
- Security release gate: `python -m security.red_team.reports` (blocks CI on any critical failure).

## Key Production Upgrades
- Move business JSON DB → managed PostgreSQL (`deployment/scripts/migrate.py` provides dry-run inventory).
- Replace in-memory rate limiting with Redis / API gateway.
- Replace HS256 dev JWT fixture with external OAuth 2.1 / OIDC + HTTPS/mTLS.
- Add Prometheus `/metrics` scraping and OpenTelemetry OTLP exporter.
