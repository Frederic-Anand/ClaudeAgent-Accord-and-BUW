"""ACORD 130 isolated tab & workflow."""

from __future__ import annotations

from pathlib import Path

import anthropic
import streamlit as st

from run_agent import (
    DEFAULT_STRUCTURED_PROMPT,
    AgentRunResult,
    MessagesRunResult,
    UploadBuffer,
    load_json_schema,
    run_agent_with_uploads,
    run_messages_with_schema,
)
from ui_shared import (
    archive_previous_open_session,
    format_size,
    init_tab_env_state,
    render_agent_followup_panel,
    render_agent_insights_expander,
    render_agent_result,
    render_env_credentials_panel,
    render_messages_result,
)

ACCORD_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACCORD_DIR.parent
SCHEMA_DIR = ACCORD_DIR / "schemas"
DEFAULT_SCHEMA_NAME = "accord-schema.json"

MODE_MESSAGES = "Messages API (Structured JSON Schema)"
MODE_AGENT = "Managed Agent (Claude Console)"

ACCORD_AGENT_PROMPT = (
    "Extract all Workers' Compensation ACORD 130 fields from the uploaded form(s) in "
    "/mnt/session/uploads/ strictly following the JSON schema in "
    "/mnt/session/uploads/{schema_name} (use its \"schema\" definition). "
    "Preserve FEIN, ZIP, and class codes as strings, flag discrepancies, and write the "
    "validated JSON output to /mnt/session/outputs/result.json."
)
ACCORD_STRUCTURED_PROMPT = (
    "Extract all Workers' Compensation ACORD 130 fields from the uploaded document(s). "
    "Never fabricate missing values; preserve identifiers, ZIP codes, FEINs, and class codes accurately."
)


def _discover_accord_schemas() -> list[Path]:
    candidates: list[Path] = []
    if SCHEMA_DIR.is_dir():
        candidates.extend(sorted(SCHEMA_DIR.glob("*.json")))
    root_schema = ROOT_DIR / DEFAULT_SCHEMA_NAME
    if root_schema.is_file() and not any(p.name == root_schema.name for p in candidates):
        candidates.append(root_schema)
    candidates.sort(key=lambda p: (0 if p.name == DEFAULT_SCHEMA_NAME else 1, p.name.lower()))
    return candidates


def render_accord_tab() -> None:
    """Render the self-contained ACORD 130 extraction tab."""
    prefix = "accord"
    init_tab_env_state(
        prefix,
        env_file=ACCORD_DIR / ".env",
        env_prefix="ACCORD_",
        fallback_env_files=(ROOT_DIR / "Accord-130" / ".env", ROOT_DIR / ".env"),
        inherit_agent_from_fallback=True,
    )

    st.subheader("ACORD 130 Extraction")
    st.caption(
        "Isolated ACORD environment (`accord/.env`), ACORD schemas (`accord/schemas/`), "
        "and ACORD-specific extraction settings."
    )

    mode = st.radio(
        "ACORD Execution Mode",
        options=[MODE_MESSAGES, MODE_AGENT],
        index=0,
        horizontal=True,
        key=f"{prefix}_mode",
    )

    creds = render_env_credentials_panel(
        prefix,
        title="ACORD Credentials & Model / Agent Config (accord/.env)",
        env_file=ACCORD_DIR / ".env",
        env_prefix="ACCORD_",
        fallback_env_files=(ROOT_DIR / "Accord-130" / ".env", ROOT_DIR / ".env"),
        inherit_agent_from_fallback=True,
        show_agent_fields=(mode == MODE_AGENT),
        show_model_fields=(mode == MODE_MESSAGES),
    )

    schema_files = _discover_accord_schemas()
    selected_schema_path: Path | None = None
    selected_schema_obj: dict[str, object] | None = None
    schema_mode_choice = "auto"
    simplify_unions = False
    max_tokens = 16384
    system_prompt = ""
    auto_approve = False
    keep_session = False
    cleanup_files = False

    with st.expander("ACORD Schema & Execution Options", expanded=True):
        if mode == MODE_MESSAGES:
            c1, c2 = st.columns(2)
            use_schema = c1.checkbox(
                "Use ACORD JSON schema (output_config / guided)",
                value=bool(schema_files),
                disabled=not schema_files,
                key=f"{prefix}_use_schema",
            )
            if schema_files and use_schema:
                schema_names = [p.name for p in schema_files]
                chosen_name = c1.selectbox(
                    "ACORD Schema file",
                    options=schema_names,
                    index=0,
                    key=f"{prefix}_schema_file",
                )
                selected_schema_path = next(p for p in schema_files if p.name == chosen_name)
                schema_mode_map = {
                    "Auto (Strict output_config, fallback to guided JSON)": "auto",
                    "Guided JSON + local validation (for large schemas)": "guided",
                    "Strict only (output_config.format)": "strict",
                }
                schema_mode_label = c2.selectbox(
                    "Schema enforcement",
                    options=list(schema_mode_map.keys()),
                    index=0,
                    key=f"{prefix}_schema_mode",
                )
                schema_mode_choice = schema_mode_map[schema_mode_label]
                simplify_unions = c2.checkbox(
                    "Simplify multi-type unions (['number', 'string'] -> string)",
                    value=False,
                    key=f"{prefix}_simplify_unions",
                )
                try:
                    selected_schema_obj = load_json_schema(selected_schema_path)
                    with st.expander("Preview unwrapped ACORD schema"):
                        st.json(selected_schema_obj)
                except Exception as exc:
                    st.error(f"Invalid schema JSON: {exc}")
                    selected_schema_obj = None
            elif not schema_files:
                st.caption("No `.json` schema files found in `accord/schemas/`.")

            c3, c4 = st.columns(2)
            max_tokens = int(
                c3.number_input(
                    "Max output tokens",
                    min_value=256,
                    max_value=128000,
                    value=16384,
                    step=1024,
                    key=f"{prefix}_max_tokens",
                )
            )
            cleanup_files = c4.checkbox(
                "Delete uploaded files after run",
                value=False,
                key=f"{prefix}_cleanup_files_msg",
            )
            system_prompt = st.text_area(
                "System prompt (optional)",
                value="",
                height=70,
                key=f"{prefix}_system_prompt",
            )
        else:
            c1, c2 = st.columns(2)
            auto_attach_schema = c1.checkbox(
                "Auto-attach ACORD schema JSON to session",
                value=bool(schema_files),
                disabled=not schema_files,
                key=f"{prefix}_auto_attach_schema",
            )
            if schema_files and auto_attach_schema:
                schema_names = [p.name for p in schema_files]
                chosen_name = c2.selectbox(
                    "ACORD Schema file",
                    options=schema_names,
                    index=0,
                    key=f"{prefix}_agent_schema_file",
                )
                selected_schema_path = next(p for p in schema_files if p.name == chosen_name)

            o1, o2, o3 = st.columns(3)
            auto_approve = o1.checkbox(
                "Auto-approve tool calls", value=False, key=f"{prefix}_auto_approve"
            )
            keep_session = o2.checkbox(
                "Keep session open for follow-up refinement",
                value=True,
                key=f"{prefix}_keep_session",
                help="Leaves the session idle after completion so you can send follow-up edit instructions.",
            )
            cleanup_files = o3.checkbox(
                "Delete uploaded input files", value=False, key=f"{prefix}_cleanup_files_agent"
            )

    if mode == MODE_MESSAGES:
        missing = [
            name
            for name, val in [
                ("ANTHROPIC_API_KEY", creds["api_key"]),
                ("Model ID", creds["model_id"]),
            ]
            if not val
        ]
    else:
        missing = [
            name
            for name, val in [
                ("ANTHROPIC_API_KEY", creds["api_key"]),
                ("AGENT_ID", creds["agent_id"]),
                ("ENVIRONMENT_ID", creds["environment_id"]),
            ]
            if not val
        ]

    if missing:
        st.warning(
            f"ACORD tab is missing: {', '.join(missing)}. "
            "Configure `accord/.env` or expand ACORD Credentials above."
        )

    uploaded_files = st.file_uploader(
        "Upload ACORD 130 document(s)",
        accept_multiple_files=True,
        key=f"{prefix}_uploader",
        help="Upload one or more ACORD 130 PDFs, scans, or supporting documents.",
    )

    schema_bytes = (
        selected_schema_path.read_bytes()
        if mode == MODE_AGENT and selected_schema_path and selected_schema_path.is_file()
        else None
    )

    if uploaded_files or (mode == MODE_AGENT and schema_bytes is not None):
        manual_count = len(uploaded_files or [])
        auto_count = (
            1
            if mode == MODE_AGENT
            and selected_schema_path is not None
            and not any(uf.name == selected_schema_path.name for uf in (uploaded_files or []))
            else 0
        )
        with st.expander(f"ACORD files to process ({manual_count + auto_count})", expanded=True):
            for uf in uploaded_files or []:
                st.write(f"- **{uf.name}** ({format_size(uf.size)})")
            if mode == MODE_AGENT and selected_schema_path is not None and schema_bytes is not None:
                if any(uf.name == selected_schema_path.name for uf in (uploaded_files or [])):
                    st.caption(f"`{selected_schema_path.name}` uploaded manually; keeping manual copy.")
                else:
                    st.write(
                        f"- **{selected_schema_path.name}** "
                        f"({format_size(len(schema_bytes))}, *auto-attached ACORD schema*)"
                    )

    if mode == MODE_MESSAGES:
        default_prompt = (
            ACCORD_STRUCTURED_PROMPT
            if selected_schema_obj is not None
            else DEFAULT_STRUCTURED_PROMPT
        )
    elif selected_schema_path is not None:
        default_prompt = ACCORD_AGENT_PROMPT.format(schema_name=selected_schema_path.name)
    else:
        default_prompt = ACCORD_STRUCTURED_PROMPT

    prompt_key = f"{prefix}_prompt_text"
    auto_key = f"{prefix}_last_auto_prompt"
    if prompt_key not in st.session_state:
        st.session_state[prompt_key] = default_prompt
        st.session_state[auto_key] = default_prompt
    elif st.session_state[prompt_key] == st.session_state.get(auto_key):
        st.session_state[prompt_key] = default_prompt
        st.session_state[auto_key] = default_prompt
    else:
        st.session_state[auto_key] = default_prompt

    prompt = st.text_area(
        "ACORD Extraction Instructions",
        key=prompt_key,
        height=110,
    )

    btn_label = "Extract ACORD Output" if mode == MODE_MESSAGES else "Run ACORD Agent"
    run_disabled = bool(missing) or not uploaded_files

    if st.button(
        btn_label,
        type="primary",
        disabled=run_disabled,
        use_container_width=True,
        key=f"{prefix}_run_btn",
    ):
        buffers = [
            UploadBuffer(filename=uf.name, data=uf.getvalue(), mime_type=uf.type or None)
            for uf in uploaded_files
        ]
        if mode == MODE_MESSAGES:
            with st.status("Running ACORD Extraction (Messages API)...", expanded=True) as box:
                status_line = st.empty()
                try:
                    msg_res = run_messages_with_schema(
                        api_key=creds["api_key"],
                        model=creds["model_id"],
                        buffers=buffers,
                        prompt=prompt,
                        json_schema=selected_schema_obj,
                        schema_mode=schema_mode_choice,  # type: ignore[arg-type]
                        simplify_unions=simplify_unions,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        cleanup_uploaded_files=cleanup_files,
                        on_status=lambda m: status_line.info(m),
                    )
                    st.session_state[f"{prefix}_last_messages_result"] = msg_res
                    box.update(
                        label=f"ACORD extraction completed in {msg_res.elapsed_seconds:.1f}s",
                        state="complete",
                        expanded=False,
                    )
                except (ValueError, RuntimeError, anthropic.APIError) as exc:
                    box.update(label="ACORD extraction failed", state="error", expanded=True)
                    st.error(f"Error: {exc}")
        else:
            if (
                selected_schema_path is not None
                and schema_bytes is not None
                and not any(b.filename == selected_schema_path.name for b in buffers)
            ):
                buffers.append(
                    UploadBuffer(
                        filename=selected_schema_path.name,
                        data=schema_bytes,
                        mime_type="application/json",
                    )
                )
            with st.status("Running ACORD Managed Agent...", expanded=True) as box:
                status_line = st.empty()
                tool_log_box = st.empty()
                live_reply_box = st.empty()
                chunks: list[str] = []
                tools: list[str] = []

                def on_status(m: str) -> None:
                    status_line.info(m)

                def on_tool(m: str) -> None:
                    tools.append(m)
                    tool_log_box.caption("Tool activity: " + " | ".join(tools))

                def on_text(chunk: str) -> None:
                    chunks.append(chunk)
                    live_reply_box.markdown("".join(chunks))

                try:
                    archive_previous_open_session(prefix, creds["api_key"])
                    agent_res = run_agent_with_uploads(
                        api_key=creds["api_key"],
                        agent_id=creds["agent_id"],
                        environment_id=creds["environment_id"],
                        buffers=buffers,
                        prompt=prompt,
                        auto_approve=auto_approve,
                        keep_session=keep_session,
                        cleanup_uploaded_files=cleanup_files,
                        session_title="ACORD 130 Extraction",
                        on_status=on_status,
                        on_text=on_text,
                        on_tool_use=on_tool,
                    )
                    st.session_state[f"{prefix}_last_agent_result"] = agent_res
                    box.update(
                        label=f"ACORD agent completed in {agent_res.elapsed_seconds:.1f}s",
                        state="complete",
                        expanded=False,
                    )
                except (ValueError, RuntimeError, anthropic.APIError) as exc:
                    box.update(label="ACORD agent failed", state="error", expanded=True)
                    st.error(f"Error: {exc}")

    if mode == MODE_MESSAGES:
        last_msg: MessagesRunResult | None = st.session_state.get(f"{prefix}_last_messages_result")
        if last_msg is not None:
            render_messages_result(prefix, last_msg, download_filename="accord_extracted.json")
    else:
        last_agent: AgentRunResult | None = st.session_state.get(f"{prefix}_last_agent_result")
        if last_agent is not None:
            render_agent_result(prefix, last_agent, reply_filename="accord_response.md")
            render_agent_followup_panel(
                prefix,
                last_agent,
                api_key=creds["api_key"],
                auto_approve=auto_approve,
            )

    render_agent_insights_expander(
        prefix, api_key=creds["api_key"], agent_id=creds["agent_id"]
    )
