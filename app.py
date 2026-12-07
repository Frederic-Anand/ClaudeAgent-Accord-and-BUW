"""Simple Streamlit frontend to upload one or more documents to Claude, using either:
1. Messages API with native `output_config.format` JSON Schema (default)
2. Managed Agents (Claude Console)

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import anthropic
import streamlit as st

from run_agent import (
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_STRUCTURED_PROMPT,
    AgentRunResult,
    MessagesRunResult,
    UploadBuffer,
    get_agent_model,
    list_agents,
    list_environments,
    list_models,
    load_config,
    load_json_schema,
    run_agent_with_uploads,
    run_messages_with_schema,
)

st.set_page_config(
    page_title="Claude Document Extractor & Agent Runner",
    page_icon="📄",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_SCHEMA_NAME = "accord-schema.json"
COMMON_MODELS = [
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "claude-haiku-4-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
]
MODE_MESSAGES = "Messages API (Structured JSON Schema)"
MODE_AGENT = "Managed Agent (Claude Console)"


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _available_schema_files() -> list[Path]:
    files = sorted(APP_DIR.glob("*.json"))
    files.sort(key=lambda p: (0 if p.name == DEFAULT_SCHEMA_NAME else 1, p.name.lower()))
    return files


def _init_session_state() -> None:
    if "config_loaded" not in st.session_state:
        api_key, agent_id, env_id = load_config()
        st.session_state["api_key"] = api_key
        st.session_state["agent_id"] = agent_id
        st.session_state["environment_id"] = env_id
        st.session_state["model_id"] = os.getenv("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL
        st.session_state["config_loaded"] = True
    st.session_state.setdefault("agents_catalog", [])
    st.session_state.setdefault("envs_catalog", [])
    st.session_state.setdefault("models_catalog", [])
    st.session_state.setdefault("last_agent_result", None)
    st.session_state.setdefault("last_messages_result", None)


_init_session_state()

st.title("Claude Document Runner")
st.caption(
    "Upload one or more documents and extract structured JSON via `output_config.format` "
    "(Messages API) or run a Claude Console Managed Agent."
)

# --------------------------------------------------------------------------- #
# Sidebar: Mode, Credentials, Schema & Options
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Execution Mode")
    mode = st.radio(
        "Mode",
        options=[MODE_MESSAGES, MODE_AGENT],
        index=0,
        label_visibility="collapsed",
    )

    st.divider()
    st.header("Configuration")

    if st.button("Reload from .env", use_container_width=True):
        api_key, agent_id, env_id = load_config()
        st.session_state["api_key"] = api_key
        st.session_state["agent_id"] = agent_id
        st.session_state["environment_id"] = env_id
        env_model = os.getenv("ANTHROPIC_MODEL", "").strip()
        if env_model:
            st.session_state["model_id"] = env_model
        st.success("Reloaded values from .env")

    api_key = st.text_input(
        "ANTHROPIC_API_KEY",
        key="api_key",
        type="password",
        help="Loaded from .env if present, or paste your Anthropic API key here.",
    )

    schema_files = _available_schema_files()
    selected_schema_path: Path | None = None
    selected_schema_obj: dict[str, object] | None = None

    if mode == MODE_MESSAGES:
        st.subheader("Model")
        col_m1, col_m2 = st.columns(2)
        if col_m1.button("Fetch Models", use_container_width=True, disabled=not api_key.strip()):
            try:
                with st.spinner("Loading models..."):
                    st.session_state["models_catalog"] = list_models(api_key.strip())
                st.success(f"Found {len(st.session_state['models_catalog'])} model(s).")
            except Exception as exc:
                st.error(f"Could not fetch models: {exc}")

        has_agent_id = bool(st.session_state.get("agent_id", "").strip())
        if col_m2.button(
            "Use Agent's Model",
            use_container_width=True,
            disabled=not (api_key.strip() and has_agent_id),
            help="Read the model configured on AGENT_ID in Claude Console.",
        ):
            try:
                detected = get_agent_model(
                    api_key.strip(), st.session_state["agent_id"].strip()
                )
                if detected:
                    st.session_state["model_id"] = detected
                    st.success(f"Using {detected}")
                else:
                    st.warning("Could not read model ID from agent.")
            except Exception as exc:
                st.error(f"Could not retrieve agent: {exc}")

        catalog_ids = [m["id"] for m in st.session_state["models_catalog"]]
        known_models = list(dict.fromkeys(catalog_ids + COMMON_MODELS))
        current_model = st.session_state.get("model_id", DEFAULT_MODEL)
        dropdown_options = known_models + ["(Custom)"]
        default_idx = (
            known_models.index(current_model)
            if current_model in known_models
            else len(known_models)
        )
        chosen_model = st.selectbox("Select Model", options=dropdown_options, index=default_idx)
        if chosen_model != "(Custom)":
            st.session_state["model_id"] = chosen_model

        model_id = st.text_input(
            "Model ID",
            key="model_id",
            help="Anthropic model ID used for client.messages.create().",
        )

        st.divider()
        st.subheader("Output Schema (output_config)")
        use_output_schema = st.checkbox(
            "Use JSON schema as output_config.format",
            value=bool(schema_files),
            disabled=not schema_files,
            help=(
                "Passes the schema natively via output_config.format (type='json_schema') "
                "without adding it to the system prompt."
            ),
        )
        schema_mode_choice = "auto"
        simplify_unions = False
        if schema_files and use_output_schema:
            schema_names = [p.name for p in schema_files]
            chosen_schema_name = st.selectbox("Schema file", options=schema_names, index=0)
            selected_schema_path = APP_DIR / chosen_schema_name
            schema_mode_map = {
                "Auto (Strict output_config, fallback to guided JSON)": "auto",
                "Guided JSON + local validation (for large schemas)": "guided",
                "Strict only (output_config.format)": "strict",
            }
            schema_mode_label = st.selectbox(
                "Schema enforcement",
                options=list(schema_mode_map.keys()),
                index=0,
                help=(
                    "Auto tries native output_config.format first and falls back to guided JSON "
                    "+ local validation if Anthropic rejects the schema grammar size."
                ),
            )
            schema_mode_choice = schema_mode_map[schema_mode_label]
            simplify_unions = st.checkbox(
                "Simplify multi-type unions (['number', 'string'] -> string)",
                value=False,
                help="Reduces compiled grammar size if strict output_config fails due to union types.",
            )
            try:
                selected_schema_obj = load_json_schema(selected_schema_path)
                with st.expander("Preview unwrapped JSON schema"):
                    st.json(selected_schema_obj)
            except Exception as exc:
                st.error(f"Invalid schema JSON: {exc}")
                selected_schema_obj = None
        elif not schema_files:
            st.caption("No `.json` schema files found in the app folder.")

        max_tokens = int(
            st.number_input(
                "Max output tokens",
                min_value=256,
                max_value=128000,
                value=16384,
                step=1024,
            )
        )
        system_prompt = st.text_area(
            "System prompt (optional)",
            value="",
            height=80,
            help="Leave empty when relying on output_config.format.",
        )
        cleanup_files = st.checkbox(
            "Delete uploaded files after run",
            value=False,
            help="Remove uploaded PDFs/images from Anthropic Files storage once finished.",
        )
    else:
        if st.button(
            "Fetch Agents & Environments",
            use_container_width=True,
            disabled=not api_key.strip(),
        ):
            try:
                with st.spinner("Querying Claude Console..."):
                    st.session_state["agents_catalog"] = list_agents(api_key.strip())
                    st.session_state["envs_catalog"] = list_environments(api_key.strip())
                st.success(
                    f"Found {len(st.session_state['agents_catalog'])} agent(s) and "
                    f"{len(st.session_state['envs_catalog'])} environment(s)."
                )
            except Exception as exc:
                st.error(f"Could not fetch resources: {exc}")

        if st.session_state["agents_catalog"]:
            agent_options = {
                f"{a['name']} ({a['id']})": str(a["id"])
                for a in st.session_state["agents_catalog"]
            }
            selected_agent_label = st.selectbox(
                "Select Agent from Console",
                options=["(Keep manual ID)"] + list(agent_options.keys()),
            )
            if selected_agent_label != "(Keep manual ID)":
                st.session_state["agent_id"] = agent_options[selected_agent_label]

        agent_id = st.text_input(
            "AGENT_ID",
            key="agent_id",
            help="Claude Console Managed Agent ID (agent_...).",
        )

        if st.session_state["envs_catalog"]:
            env_options = {
                f"{e['name']} ({e['id']})": str(e['id'])
                for e in st.session_state["envs_catalog"]
            }
            selected_env_label = st.selectbox(
                "Select Environment from Console",
                options=["(Keep manual ID)"] + list(env_options.keys()),
            )
            if selected_env_label != "(Keep manual ID)":
                st.session_state["environment_id"] = env_options[selected_env_label]

        environment_id = st.text_input(
            "ENVIRONMENT_ID",
            key="environment_id",
            help="Claude Console Environment ID (env_...).",
        )

        st.divider()
        st.subheader("Default Schema JSON")
        auto_upload_schema = st.checkbox(
            "Auto-upload schema JSON",
            value=bool(schema_files),
            disabled=not schema_files,
            help="Attach a local JSON schema file to the Managed Agent session.",
        )
        if schema_files and auto_upload_schema:
            schema_names = [p.name for p in schema_files]
            chosen_schema_name = st.selectbox("Schema file", options=schema_names, index=0)
            selected_schema_path = APP_DIR / chosen_schema_name

        st.divider()
        st.subheader("Session Options")
        auto_approve = st.checkbox("Auto-approve tool calls", value=False)
        keep_session = st.checkbox("Keep session after run", value=False)
        cleanup_files = st.checkbox("Delete uploaded input files after run", value=False)

# --------------------------------------------------------------------------- #
# Validation Banner
# --------------------------------------------------------------------------- #
if mode == MODE_MESSAGES:
    missing_config = [
        name
        for name, val in [
            ("ANTHROPIC_API_KEY", api_key.strip()),
            ("Model ID", model_id.strip()),
        ]
        if not val
    ]
else:
    missing_config = [
        name
        for name, val in [
            ("ANTHROPIC_API_KEY", api_key.strip()),
            ("AGENT_ID", agent_id.strip()),
            ("ENVIRONMENT_ID", environment_id.strip()),
        ]
        if not val
    ]

if missing_config:
    st.warning(
        f"Missing configuration: {', '.join(missing_config)}. "
        "Set them in `.env` or enter them in the sidebar."
    )

# --------------------------------------------------------------------------- #
# Main Area: Document Upload & Prompt
# --------------------------------------------------------------------------- #
uploaded_files = st.file_uploader(
    "Upload one or more documents",
    accept_multiple_files=True,
    help="Supports PDFs, plain text, Markdown, CSV, JSON, images, etc.",
)

agent_schema_bytes: bytes | None = None
if mode == MODE_AGENT and selected_schema_path is not None and selected_schema_path.is_file():
    agent_schema_bytes = selected_schema_path.read_bytes()

if uploaded_files or (mode == MODE_AGENT and agent_schema_bytes is not None):
    manual_count = len(uploaded_files or [])
    auto_count = (
        1
        if mode == MODE_AGENT
        and selected_schema_path is not None
        and not any(uf.name == selected_schema_path.name for uf in (uploaded_files or []))
        else 0
    )
    with st.expander(f"Files to send ({manual_count + auto_count})", expanded=True):
        for uf in uploaded_files or []:
            st.write(f"- **{uf.name}** ({_format_size(uf.size)})")
        if mode == MODE_AGENT and selected_schema_path is not None and agent_schema_bytes is not None:
            if any(uf.name == selected_schema_path.name for uf in (uploaded_files or [])):
                st.caption(
                    f"`{selected_schema_path.name}` was also uploaded manually; keeping the manual copy."
                )
            else:
                st.write(
                    f"- **{selected_schema_path.name}** "
                    f"({_format_size(len(agent_schema_bytes))}, *auto-attached default schema*)"
                )

if mode == MODE_MESSAGES and selected_schema_path is not None and selected_schema_obj is not None:
    st.info(
        f"Using **{selected_schema_path.name}** (mode: `{schema_mode_choice}`). "
        "Not added to the system prompt."
    )

if mode == MODE_MESSAGES:
    expected_default_prompt = (
        DEFAULT_STRUCTURED_PROMPT if selected_schema_obj is not None else DEFAULT_PROMPT
    )
elif selected_schema_path is not None:
    expected_default_prompt = (
        f"Review the uploaded document(s) in /mnt/session/uploads/ and extract all fields "
        f"strictly following the JSON schema in /mnt/session/uploads/{selected_schema_path.name} "
        "(use its \"schema\" definition). Write the valid JSON output to "
        "/mnt/session/outputs/extracted.json and return only valid JSON."
    )
else:
    expected_default_prompt = DEFAULT_PROMPT

if "prompt_text" not in st.session_state:
    st.session_state["prompt_text"] = expected_default_prompt
    st.session_state["last_auto_prompt"] = expected_default_prompt
elif st.session_state["prompt_text"] == st.session_state.get("last_auto_prompt"):
    st.session_state["prompt_text"] = expected_default_prompt
    st.session_state["last_auto_prompt"] = expected_default_prompt
else:
    st.session_state["last_auto_prompt"] = expected_default_prompt

prompt = st.text_area(
    "Instructions",
    key="prompt_text",
    height=110,
    help="Instructions sent alongside the uploaded documents.",
)

button_label = "Extract Structured Output" if mode == MODE_MESSAGES else "Send to Agent"
run_disabled = bool(missing_config) or not uploaded_files

if st.button(button_label, type="primary", disabled=run_disabled, use_container_width=True):
    buffers = [
        UploadBuffer(
            filename=uf.name,
            data=uf.getvalue(),
            mime_type=uf.type or None,
        )
        for uf in uploaded_files
    ]

    if mode == MODE_MESSAGES:
        with st.status("Calling Claude Messages API...", expanded=True) as status_box:
            status_line = st.empty()
            try:
                msg_result = run_messages_with_schema(
                    api_key=api_key.strip(),
                    model=model_id.strip(),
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
                st.session_state["last_messages_result"] = msg_result
                status_box.update(
                    label=f"Completed in {msg_result.elapsed_seconds:.1f}s",
                    state="complete",
                    expanded=False,
                )
            except (ValueError, RuntimeError, anthropic.APIError) as exc:
                status_box.update(label="Request failed", state="error", expanded=True)
                st.error(f"Error: {exc}")
    else:
        if (
            selected_schema_path is not None
            and agent_schema_bytes is not None
            and not any(b.filename == selected_schema_path.name for b in buffers)
        ):
            buffers.append(
                UploadBuffer(
                    filename=selected_schema_path.name,
                    data=agent_schema_bytes,
                    mime_type="application/json",
                )
            )

        with st.status("Running Claude Console Agent...", expanded=True) as status_box:
            status_line = st.empty()
            tool_log_box = st.empty()
            live_reply_box = st.empty()

            streamed_chunks: list[str] = []
            tool_logs: list[str] = []

            def on_status(msg: str) -> None:
                status_line.info(msg)

            def on_tool_use(msg: str) -> None:
                tool_logs.append(msg)
                tool_log_box.caption("Tool activity: " + " | ".join(tool_logs))

            def on_text(chunk: str) -> None:
                streamed_chunks.append(chunk)
                live_reply_box.markdown("".join(streamed_chunks))

            try:
                agent_result = run_agent_with_uploads(
                    api_key=api_key.strip(),
                    agent_id=agent_id.strip(),
                    environment_id=environment_id.strip(),
                    buffers=buffers,
                    prompt=prompt,
                    auto_approve=auto_approve,
                    keep_session=keep_session,
                    cleanup_uploaded_files=cleanup_files,
                    on_status=on_status,
                    on_text=on_text,
                    on_tool_use=on_tool_use,
                )
                st.session_state["last_agent_result"] = agent_result
                status_box.update(
                    label=f"Completed in {agent_result.elapsed_seconds:.1f}s",
                    state="complete",
                    expanded=False,
                )
            except (ValueError, RuntimeError, anthropic.APIError) as exc:
                status_box.update(label="Agent run failed", state="error", expanded=True)
                st.error(f"Error: {exc}")

# --------------------------------------------------------------------------- #
# Output Display
# --------------------------------------------------------------------------- #
if mode == MODE_MESSAGES:
    last_msg: MessagesRunResult | None = st.session_state.get("last_messages_result")
    if last_msg is not None:
        st.divider()
        st.subheader("Structured Output")

        if last_msg.stop_reason == "max_tokens":
            st.warning(
                "Output hit `max_tokens` and may be truncated. Increase **Max output tokens** in the sidebar."
            )
        elif last_msg.stop_reason == "refusal":
            st.warning("Claude refused the request (`stop_reason='refusal'`).")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", last_msg.model)
        c2.metric("Input Tokens", last_msg.input_tokens)
        c3.metric("Output Tokens", last_msg.output_tokens)
        c4.metric("Elapsed", f"{last_msg.elapsed_seconds:.1f}s")

        if last_msg.schema_strategy_used:
            strategy_labels = {
                "output_config": "Strict `output_config.format`",
                "guided_json_fallback": "Guided JSON fallback (schema exceeded Anthropic grammar limit)",
                "guided_json": "Guided JSON + local validation",
            }
            label = strategy_labels.get(
                last_msg.schema_strategy_used, last_msg.schema_strategy_used
            )
            if last_msg.validation_errors:
                st.warning(
                    f"Strategy: {label} — Schema validation found {len(last_msg.validation_errors)} issue(s):"
                )
                for verr in last_msg.validation_errors:
                    st.write(f"- `{verr}`")
            else:
                st.success(f"Strategy: {label} — Schema validation passed.")

        if last_msg.parsed_json is not None:
            formatted_json = json.dumps(last_msg.parsed_json, indent=2, ensure_ascii=False)
            st.download_button(
                label="Download extracted.json",
                data=formatted_json.encode("utf-8"),
                file_name="extracted.json",
                mime="application/json",
            )
            st.json(last_msg.parsed_json)
        elif last_msg.reply:
            st.markdown(last_msg.reply)
            st.download_button(
                label="Download response.md",
                data=last_msg.reply.encode("utf-8"),
                file_name="response.md",
                mime="text/markdown",
            )
        else:
            st.info("No text output was returned.")

        with st.expander("Request Details"):
            st.write(f"**Message ID:** `{last_msg.message_id}`")
            st.write(f"**Stop reason:** `{last_msg.stop_reason}`")
            if last_msg.uploaded_files:
                st.write("**Uploaded files via Files API:**")
                for item in last_msg.uploaded_files:
                    st.write(
                        f"- `{item.filename}` (ID: `{item.file_id}`, {_format_size(item.size_bytes)})"
                    )
else:
    last_result: AgentRunResult | None = st.session_state.get("last_agent_result")
    if last_result is not None:
        st.divider()
        st.subheader("Agent Output")

        col1, col2, col3 = st.columns(3)
        col1.metric("Uploaded Documents", len(last_result.uploaded_files))
        col2.metric("Output Files", len(last_result.output_files))
        col3.metric("Elapsed Time", f"{last_result.elapsed_seconds:.1f}s")

        if last_result.reply:
            st.markdown(last_result.reply)
            st.download_button(
                label="Download response.md",
                data=last_result.reply.encode("utf-8"),
                file_name="response.md",
                mime="text/markdown",
            )
        else:
            st.info("The agent returned no text message.")

        if last_result.output_files:
            st.subheader("Generated Output Files")
            for out in last_result.output_files:
                c_left, c_right = st.columns([3, 1])
                c_left.write(f"**{out.filename}** ({_format_size(out.size_bytes)})")
                c_right.download_button(
                    label="Download",
                    data=out.data,
                    file_name=out.filename,
                    mime=out.mime_type or "application/octet-stream",
                    key=f"download_{out.file_id}",
                    use_container_width=True,
                )

                if out.mime_type.startswith("image/"):
                    st.image(out.data, caption=out.filename)
                elif (
                    out.mime_type.startswith("text/")
                    or out.filename.lower().endswith(
                        (".md", ".txt", ".csv", ".json", ".py", ".log")
                    )
                ) and len(out.data) <= 200_000:
                    with st.expander(f"Preview {out.filename}"):
                        st.code(out.data.decode("utf-8", errors="replace"))

        with st.expander("Session & Upload Details"):
            st.write(f"**Session ID:** `{last_result.session_id}`")
            st.write(f"**Stop reason:** `{last_result.stop_reason}`")
            st.write("**Mounted input files:**")
            for item in last_result.uploaded_files:
                st.write(
                    f"- `{item.filename}` -> `/mnt/session/uploads{item.mount_path}` "
                    f"(ID: `{item.file_id}`, {_format_size(item.size_bytes)})"
                )
            if last_result.tool_events:
                st.write("**Tool events:**")
                for ev in last_result.tool_events:
                    st.write(f"- `{ev}`")
