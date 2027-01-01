# Customer Support REST API

A simple, standalone Customer Support REST API built with **FastAPI**, **Pydantic**, **Uvicorn**, and local **JSON files** for persistence.

## Project Structure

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

## Installation and Execution

### Linux / macOS

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

### Windows (PowerShell)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

> Using `python -m pip` and `python -m uvicorn` avoids Windows launcher path issues when folders contain spaces.

Once running (single worker), open Swagger UI at:

- **Swagger UI:** http://127.0.0.1:8000/docs
- **OpenAPI JSON:** http://127.0.0.1:8000/openapi.json

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/customers` | List customers (optional `?status=` and `?subscription_plan=`) |
| GET | `/customers/{customer_id}` | Get a customer by ID |
| GET | `/customers/{customer_id}/payments` | List a customer's payments |
| GET | `/customers/{customer_id}/refunds` | List a customer's refunds |
| GET | `/customers/{customer_id}/tickets` | List a customer's tickets |
| GET | `/payments/{payment_id}` | Get a payment by ID |
| POST | `/refunds` | Create a refund request (validates IDs, status, duplicates, and amount) |
| GET | `/refunds/{refund_id}` | Get a refund by ID |
| PATCH | `/refunds/{refund_id}` | Update a refund's `status` or `reason` |
| POST | `/tickets` | Create a support ticket |
| GET | `/tickets` | List tickets (optional `?status=`, `?priority=`, `?category=`, `?customer_id=`) |
| GET | `/tickets/{ticket_id}` | Get a ticket by ID |
| PATCH | `/tickets/{ticket_id}` | Update a ticket |
| GET | `/health` | Health check |

## Sample Data

Stored in `data/` and updated atomically using a process-level `threading.RLock`:

- **10 customers** (`cust_001`–`cust_010`) — includes active and inactive customers across `free`, `basic`, `pro`, and `enterprise` plans.
- **30 payments** (`pay_001`–`pay_030`) — includes duplicate payments (`pay_003`/`pay_004` for `cust_001`, `pay_012`/`pay_013` for `cust_004`), failed payments (`pay_007`, `pay_016`, `pay_023`, `pay_026`, `pay_027`), and a pending payment (`pay_030`).
- **5 refunds** (`ref_001`–`ref_005`) — includes `pending`, `approved`, `processed`, and `rejected` refunds.
- **10 tickets** (`tkt_001`–`tkt_010`) — includes unresolved (`open`, `in_progress`) and resolved/closed tickets.

## Refund Validation Rules

`POST /refunds` checks:
- Customer exists (`404`)
- Payment exists (`404`) and belongs to the customer (`400`)
- Payment status is `succeeded` (`400`)
- Amount is greater than `0` (`422`/`400`) and does not exceed the payment amount (`400`)
- No active (`pending`, `approved`, or `processed`) refund already exists for the same payment (`409`)
