"""BUW (Business Underwriting) isolated tab & workflow."""

from __future__ import annotations

import mimetypes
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

BUW_DIR = Path(__file__).resolve().parent
ROOT_DIR = BUW_DIR.parent
GUIDELINES_DIR = BUW_DIR / "guidelines"
SCHEMA_DIR = BUW_DIR / "schemas"

MODE_AGENT = "Managed Agent (Claude Console)"
MODE_MESSAGES = "Messages API (Structured JSON Schema)"

BUW_AGENT_PROMPT = (
    "Evaluate the uploaded BUW submission documents against the underwriting guidelines "
    "and rule engine documents in /mnt/session/uploads/. Apply controlling precedence, "
    "check eligibility, referral triggers, and discrepancies, and write structured outputs "
    "to /mnt/session/outputs/."
)
BUW_MESSAGES_PROMPT = (
    "Evaluate the provided submission documents against the underwriting guidelines and "
    "rules, and return the structured BUW assessment."
)


def _discover_files(folder: Path, extensions: tuple[str, ...]) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.name not in ("README.md", ".gitkeep")
        and p.suffix.lower() in extensions
    )


def render_buw_tab() -> None:
    """Render the self-contained BUW underwriting tab."""
    prefix = "buw"
    init_tab_env_state(
        prefix,
        env_file=BUW_DIR / ".env",
        env_prefix="BUW_",
        fallback_env_files=(ROOT_DIR / ".env",),
        inherit_agent_from_fallback=False,
    )

    st.subheader("BUW (Business Underwriting)")
    st.caption(
        "Isolated BUW environment (`buw/.env`), separate submission vs. guideline/rule-engine "
        "documents (`buw/guidelines/`), and separate BUW Agent / Environment keys."
    )

    mode = st.radio(
        "BUW Execution Mode",
        options=[MODE_AGENT, MODE_MESSAGES],
        index=0,
        horizontal=True,
        key=f"{prefix}_mode",
    )

    creds = render_env_credentials_panel(
        prefix,
        title="BUW Credentials & Agent / Model Config (buw/.env)",
        env_file=BUW_DIR / ".env",
        env_prefix="BUW_",
        fallback_env_files=(ROOT_DIR / ".env",),
        inherit_agent_from_fallback=False,
        show_agent_fields=(mode == MODE_AGENT),
        show_model_fields=(mode == MODE_MESSAGES),
    )

    schema_files = _discover_files(SCHEMA_DIR, (".json",))
    guideline_files = _discover_files(
        GUIDELINES_DIR, (".md", ".txt", ".pdf", ".json", ".csv", ".docx", ".xlsx")
    )

    selected_schema_path: Path | None = None
    selected_schema_obj: dict[str, object] | None = None
    schema_mode_choice = "auto"
    simplify_unions = False
    max_tokens = 16384
    system_prompt = ""
    auto_approve = False
    keep_session = False
    cleanup_files = False

    with st.expander("BUW Options & Output Schema", expanded=True):
        if mode == MODE_AGENT:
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
            if schema_files:
                attach_buw_schema = st.checkbox(
                    "Auto-attach BUW schema JSON from buw/schemas/",
                    value=True,
                    key=f"{prefix}_attach_schema_agent",
                )
                if attach_buw_schema:
                    chosen_name = st.selectbox(
                        "BUW Schema file",
                        options=[p.name for p in schema_files],
                        key=f"{prefix}_agent_schema_file",
                    )
                    selected_schema_path = SCHEMA_DIR / chosen_name
        else:
            c1, c2 = st.columns(2)
            use_schema = c1.checkbox(
                "Use BUW JSON schema (buw/schemas/)",
                value=bool(schema_files),
                disabled=not schema_files,
                key=f"{prefix}_use_schema",
            )
            if schema_files and use_schema:
                chosen_name = c1.selectbox(
                    "BUW Schema file",
                    options=[p.name for p in schema_files],
                    key=f"{prefix}_schema_file",
                )
                selected_schema_path = SCHEMA_DIR / chosen_name
                schema_mode_map = {
                    "Auto (Strict output_config, fallback to guided JSON)": "auto",
                    "Guided JSON + local validation": "guided",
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
                    "Simplify multi-type unions",
                    value=False,
                    key=f"{prefix}_simplify_unions",
                )
                try:
                    selected_schema_obj = load_json_schema(selected_schema_path)
                    with st.expander("Preview BUW schema"):
                        st.json(selected_schema_obj)
                except Exception as exc:
                    st.error(f"Invalid BUW schema JSON: {exc}")
                    selected_schema_obj = None
            elif not schema_files:
                st.caption("Optional: place BUW output `.json` schemas in `buw/schemas/`.")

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
                "BUW System prompt (optional)",
                value="",
                height=70,
                key=f"{prefix}_system_prompt",
            )

    if mode == MODE_AGENT:
        missing = [
            name
            for name, val in [
                ("ANTHROPIC_API_KEY", creds["api_key"]),
                ("AGENT_ID", creds["agent_id"]),
                ("ENVIRONMENT_ID", creds["environment_id"]),
            ]
            if not val
        ]
    else:
        missing = [
            name
            for name, val in [
                ("ANTHROPIC_API_KEY", creds["api_key"]),
                ("Model ID", creds["model_id"]),
            ]
            if not val
        ]

    if missing:
        st.warning(
            f"BUW tab is missing: {', '.join(missing)}. "
            "Configure `buw/.env` (or `BUW_*` keys) or expand BUW Credentials above."
        )

    col_sub, col_guide = st.columns(2)
    with col_sub:
        submission_uploads = st.file_uploader(
            "1. BUW Submission / Account Documents",
            accept_multiple_files=True,
            key=f"{prefix}_submission_uploader",
            help="Upload ACORD JSON/PDFs, loss runs, supplemental apps, payroll/financial files, etc.",
        )
    with col_guide:
        guideline_uploads = st.file_uploader(
            "2. Underwriting Guidelines / Rule Engine Docs",
            accept_multiple_files=True,
            key=f"{prefix}_guidelines_uploader",
            help="Upload rule engine markdown, controlling precedence docs, or underwriting manuals.",
        )

    selected_local_guidelines: list[Path] = []
    if guideline_files:
        with st.expander(
            f"Local guideline/rule files in buw/guidelines/ ({len(guideline_files)})",
            expanded=True,
        ):
            for gf in guideline_files:
                if st.checkbox(
                    f"Include `{gf.name}` ({format_size(gf.stat().st_size)})",
                    value=True,
                    key=f"{prefix}_local_guideline_{gf.name}",
                ):
                    selected_local_guidelines.append(gf)

    all_file_names = (
        [uf.name for uf in (submission_uploads or [])]
        + [uf.name for uf in (guideline_uploads or [])]
        + [gf.name for gf in selected_local_guidelines]
    )
    if all_file_names or (mode == MODE_AGENT and selected_schema_path is not None):
        with st.expander("BUW files queued for this run", expanded=False):
            for uf in submission_uploads or []:
                st.write(f"- [Submission] **{uf.name}** ({format_size(uf.size)})")
            for uf in guideline_uploads or []:
                st.write(f"- [Guideline] **{uf.name}** ({format_size(uf.size)})")
            for gf in selected_local_guidelines:
                st.write(f"- [Local Guideline] **{gf.name}** ({format_size(gf.stat().st_size)})")
            if mode == MODE_AGENT and selected_schema_path is not None:
                st.write(f"- [BUW Schema] **{selected_schema_path.name}**")

    default_prompt = (
        BUW_AGENT_PROMPT
        if mode == MODE_AGENT
        else (BUW_MESSAGES_PROMPT if selected_schema_obj is not None else DEFAULT_STRUCTURED_PROMPT)
    )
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
        "BUW Underwriting Instructions",
        key=prompt_key,
        height=115,
    )

    has_any_input = bool(submission_uploads or guideline_uploads or selected_local_guidelines)
    btn_label = "Run BUW Agent" if mode == MODE_AGENT else "Run BUW Evaluation"
    run_disabled = bool(missing) or not has_any_input

    if st.button(
        btn_label,
        type="primary",
        disabled=run_disabled,
        use_container_width=True,
        key=f"{prefix}_run_btn",
    ):
        buffers: list[UploadBuffer] = []
        seen_names: set[str] = set()

        for uf in list(submission_uploads or []) + list(guideline_uploads or []):
            buffers.append(
                UploadBuffer(filename=uf.name, data=uf.getvalue(), mime_type=uf.type or None)
            )
            seen_names.add(uf.name)

        for gf in selected_local_guidelines:
            if gf.name not in seen_names:
                mime, _ = mimetypes.guess_type(gf.name)
                buffers.append(UploadBuffer(filename=gf.name, data=gf.read_bytes(), mime_type=mime))
                seen_names.add(gf.name)

        if mode == MODE_AGENT:
            if (
                selected_schema_path is not None
                and selected_schema_path.is_file()
                and selected_schema_path.name not in seen_names
            ):
                buffers.append(
                    UploadBuffer(
                        filename=selected_schema_path.name,
                        data=selected_schema_path.read_bytes(),
                        mime_type="application/json",
                    )
                )

            with st.status("Running BUW Managed Agent...", expanded=True) as box:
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
                        session_title="BUW Underwriting Run",
                        on_status=on_status,
                        on_text=on_text,
                        on_tool_use=on_tool,
                    )
                    st.session_state[f"{prefix}_last_agent_result"] = agent_res
                    box.update(
                        label=f"BUW agent completed in {agent_res.elapsed_seconds:.1f}s",
                        state="complete",
                        expanded=False,
                    )
                except (ValueError, RuntimeError, anthropic.APIError) as exc:
                    box.update(label="BUW agent failed", state="error", expanded=True)
                    st.error(f"Error: {exc}")
        else:
            with st.status("Running BUW Evaluation (Messages API)...", expanded=True) as box:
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
                        label=f"BUW evaluation completed in {msg_res.elapsed_seconds:.1f}s",
                        state="complete",
                        expanded=False,
                    )
                except (ValueError, RuntimeError, anthropic.APIError) as exc:
                    box.update(label="BUW evaluation failed", state="error", expanded=True)
                    st.error(f"Error: {exc}")

    if mode == MODE_AGENT:
        last_agent: AgentRunResult | None = st.session_state.get(f"{prefix}_last_agent_result")
        if last_agent is not None:
            render_agent_result(prefix, last_agent, reply_filename="buw_response.md")
            render_agent_followup_panel(
                prefix,
                last_agent,
                api_key=creds["api_key"],
                auto_approve=auto_approve,
            )
    else:
        last_msg: MessagesRunResult | None = st.session_state.get(f"{prefix}_last_messages_result")
        if last_msg is not None:
            render_messages_result(prefix, last_msg, download_filename="buw_output.json")

    render_agent_insights_expander(
        prefix, api_key=creds["api_key"], agent_id=creds["agent_id"]
    )
