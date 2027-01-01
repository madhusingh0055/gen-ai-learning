# FastAPI Hello World

A minimal FastAPI project.

## Setup

```powershell
cd fastapi-hello-world
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python -m uvicorn main:app --reload
```

## Endpoints

- `GET /` — Returns `{"message": "Hello, World!"}`
- `GET /hello/{name}` — Returns `{"message": "Hello, <name>!"}`
- `GET /health` — Returns `{"status": "ok"}`
- `GET /docs` — Interactive Swagger UI documentation
