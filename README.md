# Claude Document Extractor & Agent Runner (Python 3.13)

General Python 3.13 CLI script (`run_agent.py`) and Streamlit web app (`app.py`) to upload one or more documents and either:
- **Messages API (Structured JSON Output)**: Passes a JSON schema (such as `accord-schema.json`) natively via `output_config={"format": {"type": "json_schema", "schema": ...}}` without putting the schema in the system prompt.
- **Managed Agent (Claude Console)**: Mounts uploaded files in `/mnt/session/uploads/`, streams the agent's response, and downloads any files created in `/mnt/session/outputs/`.

## 1. Setup (Python 3.13)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Configure `.env`

Copy `.env.example` to `.env` and fill in your values:

```env
ANTHROPIC_API_KEY=sk-ant-...
AGENT_ID=agent_...
ENVIRONMENT_ID=env_...
```

## 3. Run the Streamlit Frontend (`app.py`)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

- Defaults to **Messages API (Structured JSON Schema)** with `accord-schema.json` automatically selected for `output_config.format`.
- You can switch to **Managed Agent (Claude Console)** anytime from the sidebar.

## 4. Run the CLI Script (`run_agent.py`)

```powershell
# Messages API structured JSON extraction using accord-schema.json (output_config.format)
.\.venv\Scripts\python.exe run_agent.py document.pdf --schema accord-schema.json -o results

# Managed Agent mode (one or multiple documents)
.\.venv\Scripts\python.exe run_agent.py report.pdf data.csv notes.txt -p "Cross-reference these files"

# List available Console agents and environments
.\.venv\Scripts\python.exe run_agent.py --list-agents --list-environments
```
