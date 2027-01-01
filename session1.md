# Session 1 — FastAPI Hello World Project

**Date:** 2027-01-01  
**Project Folder:** `d:\Gen AI\fastapi-hello-world`

## Goal
Create a minimal FastAPI Hello World project and verify how to install dependencies and run it on Windows PowerShell.

## Changes Made (What, Why & Use)

### 1. [main.py](file:///d:/Gen%20AI/fastapi-hello-world/main.py)
- **What changed:** Created a FastAPI app with `GET /`, `GET /hello/{name}`, and `GET /health`.
- **Why we did it:** To establish the smallest working web API before building larger projects, and verify routing, path parameters, and JSON responses.
- **What it's used for:**
  - `GET /`: Basic smoke test returning `{"message": "Hello, World!"}`.
  - `GET /hello/{name}`: Demonstrates dynamic **path parameters** (`{name}` in the URL becomes the Python argument `name`).
  - `GET /health`: Standard endpoint used to confirm the server is alive and responding.

### 2. [requirements.txt](file:///d:/Gen%20AI/fastapi-hello-world/requirements.txt)
- **What changed:** Listed `fastapi>=0.115.0` and `uvicorn[standard]>=0.30.0`.
- **Why we did it:** So anyone can install the exact libraries this project needs with one command instead of installing packages manually one by one.
- **What it's used for:** `fastapi` is the web framework for defining endpoints; `uvicorn` is the ASGI web server that actually listens on a port and runs the FastAPI app. `[standard]` adds helpful extras like fast file watching for `--reload`.

### 3. [.gitignore](file:///d:/Gen%20AI/fastapi-hello-world/.gitignore)
- **What changed:** Ignored `.venv/`, `__pycache__/`, `*.py[cod]`, and `.env`.
- **Why we did it:** Virtual environments and compiled bytecode are large and machine-specific, and `.env` holds private secrets.
- **What it's used for:** Keeps Git repositories clean, small, and safe from accidentally committing credentials or local environment files.

### 4. [README.md](file:///d:/Gen%20AI/fastapi-hello-world/README.md)
- **What changed:** Documented virtual environment setup, install command, server startup command, and available endpoints.
- **Why we did it:** To give a repeatable reference for setting up and running the project from scratch.
- **What it's used for:** Onboarding yourself or others quickly without having to remember commands.

## Issue Encountered & Resolution
- **Error:** Running `pip install -r requirements.txt` inside `.venv` failed with:
  ```text
  ERROR: unknown command "D:\Gen AI\fastapi-hello-world\.venv\Scripts\pip.exe"
  ```
- **Why it happened:** The `pip.exe` wrapper executable passed its own path (which contains a space in `Gen AI`) as the first argument to `pip`, so `pip` mistook the exe path for a subcommand.
- **Environment Checked:** Confirmed `.venv` runs **Python 3.15.3** with `pip 26.3`, and `python -m pip` works cleanly.
- **Fix & Why it helps:** Updated [README.md](file:///d:/Gen%20AI/fastapi-hello-world/README.md) to use:
  - `python -m pip install -r requirements.txt`
  - `python -m uvicorn main:app --reload`
  
  Running `python -m <tool>` guarantees you invoke the module belonging to your **currently active Python interpreter**, completely bypassing broken `.exe` wrapper scripts and path-with-spaces bugs.

## Verification
- Confirmed `.venv` has `fastapi 0.170.9`, `pydantic 2.14.4`, `uvicorn 0.58.0`, and `starlette 1.11.2`.
