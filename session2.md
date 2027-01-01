# Session 2 — Standalone Customer Support REST API

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\backend`

## Goal
Build a simple, standalone Customer Support REST API using FastAPI, Pydantic, Uvicorn, and local JSON files as persistent storage (no SQL, ORM, auth, frontend, Docker, or AI).

## Project Structure Created
```text
backend/
├── main.py
├── database.py
├── schemas.py
├── routers/
│   ├── __init__.py
│   ├── customers.py
│   ├── payments.py
│   ├── refunds.py
│   └── tickets.py
├── data/
│   ├── customers.json
│   ├── payments.json
│   ├── refunds.json
│   └── tickets.json
├── requirements.txt
└── README.md
```
**Why split files this way?** Separating **app wiring** (`main.py`), **storage** (`database.py`), **data validation** (`schemas.py`), **routes** (`routers/`), and **data** (`data/`) keeps each file short and focused on one responsibility. Later, if you switch from JSON files to PostgreSQL, you mostly only rewrite `database.py` without touching your endpoints or schemas.

## Changes Made (What, Why & Use)

### 1. [database.py](file:///d:/Gen%20AI/backend/database.py) — JSON Persistence Layer
- **Reusable helpers (`read_records`, `write_records`, `filter_records`, `get_record_by_id`, `create_record`, `update_record`):**
  - **Why:** Avoids repeating `open(...)` and `json.load/dump(...)` logic in every endpoint.
  - **Use:** Gives every router a simple, consistent way to read, filter, create, and update records.
- **`generate_id(prefix)` and `current_timestamp()`:**
  - **Why:** Clients shouldn't invent IDs or timestamps—the server must guarantee uniqueness and consistent UTC formatting (`ISO 8601`).
  - **Use:** Automatically produces readable IDs like `ref_a1b2c3d4` and UTC timestamps like `2027-01-01T12:30:00Z`.
- **Process-level `threading.RLock()` (`lock`):**
  - **Why:** If two requests arrive at the same time (e.g., two duplicate refund requests), both could read the old file, think no refund exists, and overwrite each other's changes (a **race condition**). `RLock` (re-entrant lock) lets a function hold the lock while calling helper functions that also acquire the same lock, preventing deadlocks.
  - **Use:** Ensures read → validate → write runs safely as one uninterrupted step inside a single worker process.
- **Atomic writes (`NamedTemporaryFile` + `flush()` + `os.fsync()` + `os.replace()`):**
  - **Why:** Writing directly to `refunds.json` risks leaving a half-written, corrupted JSON file if the app crashes mid-write.
  - **Use:** Writes the full new JSON to a temp file in the same folder first, flushes it to disk, and swaps it into place instantaneously (`os.replace`).

### 2. [schemas.py](file:///d:/Gen%20AI/backend/schemas.py) — Pydantic Validation Models
- **Separate response vs. request models (`Refund` vs. `RefundCreate` / `RefundUpdate`, `Ticket` vs. `TicketCreate` / `TicketUpdate`):**
  - **Why:** Users shouldn't send server-controlled fields like `id` or `created_at` when creating a record, and `PATCH` updates should allow sending only the fields being changed.
  - **Use:** FastAPI automatically validates incoming JSON, rejects bad types/values with `422 Unprocessable Entity`, and generates accurate Swagger UI request/response examples.
- **`ConfigDict(extra="forbid")`:**
  - **Why:** Catches typos like `"ammount": 10` instead of silently ignoring unknown fields.
  - **Use:** Forces clean, predictable API contracts.
- **`Literal[...]` enums (e.g. `TicketStatus`, `RefundStatus`, `SubscriptionPlan`):**
  - **Why:** Prevents invalid statuses like `"doned"` or `"super_urgent"`.
  - **Use:** Restricts fields to valid options and turns them into dropdowns in Swagger UI.
- **`Field(gt=0)` and `Field(min_length=1)`:**
  - **Why:** Rejects invalid amounts like `0` or `-50` and empty strings at the boundary before hitting business logic.
  - **Use:** Cleaner validation with zero manual boilerplate.

### 3. [main.py](file:///d:/Gen%20AI/backend/main.py) — App Entrypoint
- **What changed:** Created the FastAPI app, attached all four routers with `app.include_router(...)`, and defined `GET /health`.
- **Why:** Keeps the entrypoint tiny and readable instead of putting all 14 endpoints in one giant file.
- **Use:** Acts as the central switchboard Uvicorn loads (`main:app`).

### 4. Routers (`routers/*.py`) — `APIRouter` Organization
- **[routers/customers.py](file:///d:/Gen%20AI/backend/routers/customers.py):**
  - `GET /customers` (optional `?status=` & `?subscription_plan=`), `GET /customers/{customer_id}`, and nested `/payments`, `/refunds`, `/tickets`.
  - **Why:** Grouping related sub-resources under `/customers/{id}/...` makes it easy to inspect a customer's complete history (and returns `404` if the customer doesn't exist via `_ensure_customer_exists`).
- **[routers/payments.py](file:///d:/Gen%20AI/backend/routers/payments.py):**
  - `GET /payments/{payment_id}`.
  - **Why:** Allows direct lookup of a single payment record by ID (returns `404` if missing).
- **[routers/refunds.py](file:///d:/Gen%20AI/backend/routers/refunds.py):**
  - `POST /refunds` (`201 Created`), `GET /refunds/{refund_id}`, `PATCH /refunds/{refund_id}`.
  - **Why each validation rule matters (executed under `db.lock`):**
    1. Customer exists (`404`) & payment exists (`404`) — Prevents orphan refunds referencing nonexistent records.
    2. `payment["customer_id"] == payload.customer_id` (`400`) — Stops refunding someone else's payment.
    3. `payment["status"] == "succeeded"` (`400`) — You can't refund a `failed` or `pending` charge that was never captured.
    4. Stripped `reason` is non-empty (`400`) — Catches whitespace-only strings like `"   "` that pass Pydantic's `min_length=1`.
    5. `amount <= payment["amount"]` (`400`) — Prevents over-refunding more than the customer paid (rounded to 2 decimals to avoid float precision glitches).
    6. No active (`pending`, `approved`, `processed`) refund exists for the same `payment_id` (`409 Conflict`) — Prevents double-refunding the same payment. (A previously `rejected` refund still allows a new appeal/request.)
    7. Reactivating a `rejected` refund checks no other active refund exists (`409`) — Closes a sneaky bypass via `PATCH`.
  - **Why HTTP status codes matter:** `201` means a new resource was created, `400` means invalid business rule/input, `404` means resource not found, `409` means state conflict (duplicate), and `422` means schema validation failed.
- **[routers/tickets.py](file:///d:/Gen%20AI/backend/routers/tickets.py):**
  - `POST /tickets` (`201`), `GET /tickets` (optional `?status=`, `?priority=`, `?category=`, `?customer_id=`), `GET /tickets/{ticket_id}`, `PATCH /tickets/{ticket_id}`.
  - **Why:** Supports full create/read/filter/update workflows for support issues while rejecting empty `PATCH` payloads (`400`) and unknown customer IDs (`404`).

### 5. Sample Data (`data/*.json`)
- **What changed:**
  - [customers.json](file:///d:/Gen%20AI/backend/data/customers.json): 10 customers (`cust_001`–`cust_010`) — 7 active, 3 inactive.
  - [payments.json](file:///d:/Gen%20AI/backend/data/payments.json): 30 payments (`pay_001`–`pay_030`) — duplicate pairs (`pay_003`/`pay_004`, `pay_012`/`pay_013`), 5 failed (`pay_007`, `pay_016`, `pay_023`, `pay_026`, `pay_027`), 1 pending (`pay_030`).
  - [refunds.json](file:///d:/Gen%20AI/backend/data/refunds.json): 5 refunds (`ref_001`–`ref_005`) — 2 pending, 1 approved, 1 processed, 1 rejected.
  - [tickets.json](file:///d:/Gen%20AI/backend/data/tickets.json): 10 tickets (`tkt_001`–`tkt_010`) — 4 open, 2 in progress, 2 resolved, 2 closed.
- **Why:** Realistic edge cases let you actually test real support scenarios (e.g., spotting duplicate charges, rejecting refunds for failed payments, blocking duplicate refund requests, filtering unresolved tickets).

### 6. [requirements.txt](file:///d:/Gen%20AI/backend/requirements.txt) & [README.md](file:///d:/Gen%20AI/backend/README.md)
- **Why:** Reproducible dependency install and clear startup instructions for both Windows PowerShell and Linux/macOS.

## Verification
- Ran automated integration test (`test_api.py`) against a live Uvicorn server (`127.0.0.1:8012`):
  - Verified sample data counts, foreign keys, and required edge cases.
  - Verified all 14 endpoints, query filters, `/docs`, and `/openapi.json`.
  - Verified error codes (`400`, `404`, `409`, `422`), rejected-refund retry, reactivation conflict, and empty `PATCH` rejection.
  - Restored `data/*.json` files to their original clean state afterward.
- Result: All checks passed.

## Startup Command (Windows PowerShell)
```powershell
cd "d:\Gen AI\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```
Swagger UI: `http://127.0.0.1:8000/docs`
