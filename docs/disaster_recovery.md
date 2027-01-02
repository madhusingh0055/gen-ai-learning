# CloudDesk Disaster Recovery Guide

## Backup
```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m deployment.scripts.backup
```
Creates a timestamped ZIP archive of `backend/data/`.

## Restore (with Zip-Slip protection)
```powershell
& "d:\Gen AI\ai_service\.venv\Scripts\python.exe" -m deployment.scripts.restore <backup.zip> <target_dir>
```

## Recovery Checklist
1. Verify backup integrity and restore to an isolated staging directory first.
2. Validate record counts against `python -m deployment.scripts.migrate`.
3. Verify `/health` across `backend`, `ai-api`, `a2a-billing`, and `a2a-refund`.
4. Confirm security audit log integrity and re-run `python -m security.red_team.reports`.
5. For PostgreSQL in production, enable automated point-in-time recovery (PITR) and quarterly restore drills.
