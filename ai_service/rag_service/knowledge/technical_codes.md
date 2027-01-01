# CloudDesk Technical Error Codes and Identifiers

## Authentication and Service Errors

### ERR-401 — Authentication Failure
Error code `ERR-401` indicates an invalid, missing, or expired API token or session credential. To resolve `ERR-401`, verify your `NVIDIA_API_KEY` environment variable, refresh expired login credentials, or rotate revoked tokens under Security Settings. Repeated `ERR-401` login failures trigger a 15-minute account lock.

### ERR-503 — Service Unavailable
Error code `ERR-503` indicates temporary downstream unavailability or maintenance. Retry requests with exponential backoff starting at 2 seconds and check the CloudDesk status page before opening an urgent incident ticket.

## Billing Transaction Codes

### PAY-102 — Duplicate Transaction
Billing code `PAY-102` flags a duplicate payment detected for the same customer and billing period (for example, `pay_003` and `pay_004` for `cust_001`). Duplicate `PAY-102` transactions qualify for a full refund with zero processing fee.

### PAY-103 — Payment Timeout
Billing code `PAY-103` indicates a gateway timeout while waiting for card issuer confirmation. Check whether the charge remains in `pending` state for up to 24 hours before submitting a retry or opening a billing ticket.

## Plan Identifiers and Versions

CloudDesk tracks subscription plans with internal codes: `PLAN-FREE` (Free), `PLAN-BASIC` (Basic $19/month), `PLAN-PRO` (Pro $49/month), and `PLAN-ENT` (Enterprise $199/month).

The current desktop client release is `v4.2.1` (minimum supported API client `v3.8.0`). Configuration uses environment variables `BUSINESS_API_URL`, `REQUEST_TIMEOUT_SECONDS=10`, and `LOG_LEVEL=INFO`.
