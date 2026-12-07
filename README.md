# ClaudeConnect — ACORD & BUW Workspaces (Python 3.13)

Multi-tab Streamlit app (`app.py`) and general CLI runner (`run_agent.py`) with isolated environments, schemas, document structures, and credentials for **ACORD 130** and **BUW**.

## Folder Structure

- `accord/` — Isolated ACORD 130 module (`accord/.env`, `accord/schemas/`, `accord/tab.py`, `accord/app.py`)
- `buw/` — Isolated BUW module (`buw/.env`, `buw/guidelines/`, `buw/schemas/`, `buw/tab.py`, `buw/app.py`)
- `run_agent.py` — Shared Python 3.13 CLI and API engine (Messages API + Managed Agents)
- `ui_shared.py` — Shared Streamlit UI components scoped per tab
- `app.py` — Combined Streamlit app with separate **ACORD** and **BUW** tabs

## 1. Setup (Python 3.13)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Configure Separate `.env` Files

- **ACORD:** Copy `accord/.env.example` to `accord/.env` and set your ACORD `ANTHROPIC_API_KEY`, `AGENT_ID`, `ENVIRONMENT_ID` (falls back to root `.env` if not created).
- **BUW:** Copy `buw/.env.example` to `buw/.env` and set your separate BUW `ANTHROPIC_API_KEY`, `AGENT_ID`, `ENVIRONMENT_ID` (BUW never inherits ACORD's `AGENT_ID` or `ENVIRONMENT_ID`).

## 3. Run the Streamlit App

Combined two-tab app:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or run either environment completely standalone:
```powershell
.\.venv\Scripts\python.exe -m streamlit run accord/app.py
.\.venv\Scripts\python.exe -m streamlit run buw/app.py
```

## 4. Run the CLI Script (`run_agent.py`)

```powershell
# ACORD structured JSON extraction
.\.venv\Scripts\python.exe run_agent.py document.pdf --schema accord/schemas/accord-schema.json -o results

# Managed Agent mode (one or multiple documents)
.\.venv\Scripts\python.exe run_agent.py submission.pdf guidelines.md --env-file buw/.env -p "Evaluate submission against guidelines"
```
