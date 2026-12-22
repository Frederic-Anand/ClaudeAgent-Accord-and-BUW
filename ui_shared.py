"""Shared Streamlit UI helpers with strict per-tab session state isolation."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

import anthropic
import streamlit as st

from run_agent import (
    DEFAULT_MODEL,
    AgentInsights,
    AgentRunResult,
    DownloadedOutput,
    MessagesRunResult,
    archive_agent_session,
    continue_agent_session,
    fetch_agent_insights,
    get_agent_model,
    list_agents,
    list_environments,
    list_models,
    load_scoped_env,
)

COMMON_MODELS = [
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "claude-haiku-4-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
]


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _env_signature(env_file: Path, fallback_env_files: Sequence[Path]) -> tuple[tuple[str, int], ...]:
    sig: list[tuple[str, int]] = []
    for path in (env_file, *fallback_env_files):
        mtime = path.stat().st_mtime_ns if path.is_file() else 0
        sig.append((str(path), mtime))
    return tuple(sig)


def _apply_env_values(prefix: str, cfg: dict[str, str]) -> None:
    values = {
        "api_key": cfg["api_key"],
        "agent_id": cfg["agent_id"],
        "environment_id": cfg["environment_id"],
        "model_id": cfg["model"] or DEFAULT_MODEL,
    }
    for field_name, val in values.items():
        st.session_state[f"{prefix}_val_{field_name}"] = val
        st.session_state[f"{prefix}_{field_name}"] = val
    st.session_state[f"{prefix}_env_source"] = cfg["env_source"]


def init_tab_env_state(
    prefix: str,
    *,
    env_file: Path,
    env_prefix: str = "",
    fallback_env_files: Sequence[Path] = (),
    inherit_agent_from_fallback: bool = True,
) -> None:
    """Initialize isolated session_state credentials for a tab, auto-reloading if .env changes."""
    sig_key = f"{prefix}_env_signature"
    current_sig = _env_signature(env_file, fallback_env_files)
    if st.session_state.get(sig_key) != current_sig:
        cfg = load_scoped_env(
            env_file,
            prefix=env_prefix,
            fallback_env_files=fallback_env_files,
            inherit_agent_from_fallback=inherit_agent_from_fallback,
        )
        _apply_env_values(prefix, cfg)
        st.session_state[sig_key] = current_sig
    else:
        # Restore any widget keys that Streamlit garbage-collected while hidden in another mode.
        for field_name in ("api_key", "agent_id", "environment_id", "model_id"):
            widget_key = f"{prefix}_{field_name}"
            if widget_key not in st.session_state:
                st.session_state[widget_key] = st.session_state.get(
                    f"{prefix}_val_{field_name}", ""
                )

    st.session_state.setdefault(f"{prefix}_agents_catalog", [])
    st.session_state.setdefault(f"{prefix}_envs_catalog", [])
    st.session_state.setdefault(f"{prefix}_models_catalog", [])
    st.session_state.setdefault(f"{prefix}_last_agent_result", None)
    st.session_state.setdefault(f"{prefix}_last_messages_result", None)


def render_env_credentials_panel(
    prefix: str,
    *,
    title: str,
    env_file: Path,
    env_prefix: str = "",
    fallback_env_files: Sequence[Path] = (),
    inherit_agent_from_fallback: bool = True,
    show_agent_fields: bool = True,
    show_model_fields: bool = True,
) -> dict[str, str]:
    """Render an isolated credentials & agent/model panel scoped to one tab."""
    with st.expander(title, expanded=False):
        col_info, col_btn = st.columns([3, 1])
        col_info.caption(
            f"Env file: `{env_file}` "
            + ("(loaded)" if env_file.is_file() else "(not found — using fallback/manual)")
        )
        if col_btn.button("Reload .env", key=f"{prefix}_reload_env", use_container_width=True):
            cfg = load_scoped_env(
                env_file,
                prefix=env_prefix,
                fallback_env_files=fallback_env_files,
                inherit_agent_from_fallback=inherit_agent_from_fallback,
            )
            _apply_env_values(prefix, cfg)
            st.success(f"Reloaded credentials for {prefix.upper()}.")

        api_key = st.text_input(
            "ANTHROPIC_API_KEY",
            key=f"{prefix}_api_key",
            type="password",
        )
        st.session_state[f"{prefix}_val_api_key"] = api_key

        agent_id = st.session_state.get(f"{prefix}_val_agent_id", "")
        environment_id = st.session_state.get(f"{prefix}_val_environment_id", "")
        model_id = st.session_state.get(f"{prefix}_val_model_id", DEFAULT_MODEL)

        if show_agent_fields:
            if st.button(
                "Fetch Agents & Environments",
                key=f"{prefix}_fetch_agents",
                disabled=not api_key.strip(),
            ):
                try:
                    with st.spinner("Querying Claude Console..."):
                        st.session_state[f"{prefix}_agents_catalog"] = list_agents(api_key.strip())
                        st.session_state[f"{prefix}_envs_catalog"] = list_environments(
                            api_key.strip()
                        )
                    st.success(
                        f"Found {len(st.session_state[f'{prefix}_agents_catalog'])} agent(s) "
                        f"and {len(st.session_state[f'{prefix}_envs_catalog'])} environment(s)."
                    )
                except Exception as exc:
                    st.error(f"Could not fetch resources: {exc}")

            c_a, c_e = st.columns(2)
            with c_a:
                agents_cat = st.session_state[f"{prefix}_agents_catalog"]
                if agents_cat:
                    agent_opts = {f"{a['name']} ({a['id']})": str(a["id"]) for a in agents_cat}
                    picked = st.selectbox(
                        "Pick Agent",
                        options=["(Keep manual ID)"] + list(agent_opts.keys()),
                        key=f"{prefix}_pick_agent",
                    )
                    if picked != "(Keep manual ID)":
                        st.session_state[f"{prefix}_agent_id"] = agent_opts[picked]
                agent_id = st.text_input("AGENT_ID", key=f"{prefix}_agent_id")
                st.session_state[f"{prefix}_val_agent_id"] = agent_id

            with c_e:
                envs_cat = st.session_state[f"{prefix}_envs_catalog"]
                if envs_cat:
                    env_opts = {f"{e['name']} ({e['id']})": str(e["id"]) for e in envs_cat}
                    picked_env = st.selectbox(
                        "Pick Environment",
                        options=["(Keep manual ID)"] + list(env_opts.keys()),
                        key=f"{prefix}_pick_env",
                    )
                    if picked_env != "(Keep manual ID)":
                        st.session_state[f"{prefix}_environment_id"] = env_opts[picked_env]
                environment_id = st.text_input("ENVIRONMENT_ID", key=f"{prefix}_environment_id")
                st.session_state[f"{prefix}_val_environment_id"] = environment_id

        if show_model_fields:
            col_m1, col_m2 = st.columns(2)
            if col_m1.button(
                "Fetch Models",
                key=f"{prefix}_fetch_models",
                disabled=not api_key.strip(),
                use_container_width=True,
            ):
                try:
                    with st.spinner("Loading models..."):
                        st.session_state[f"{prefix}_models_catalog"] = list_models(api_key.strip())
                    st.success(
                        f"Found {len(st.session_state[f'{prefix}_models_catalog'])} model(s)."
                    )
                except Exception as exc:
                    st.error(f"Could not fetch models: {exc}")

            saved_agent_id = st.session_state.get(f"{prefix}_val_agent_id", "").strip()
            has_agent = bool(saved_agent_id)
            if col_m2.button(
                "Use Agent's Model",
                key=f"{prefix}_use_agent_model",
                disabled=not (api_key.strip() and has_agent),
                use_container_width=True,
            ):
                try:
                    detected = get_agent_model(api_key.strip(), saved_agent_id)
                    if detected:
                        st.session_state[f"{prefix}_model_id"] = detected
                        st.session_state[f"{prefix}_val_model_id"] = detected
                        st.success(f"Using {detected}")
                    else:
                        st.warning("Could not read model ID from agent.")
                except Exception as exc:
                    st.error(f"Could not retrieve agent: {exc}")

            catalog_ids = [m["id"] for m in st.session_state[f"{prefix}_models_catalog"]]
            known_models = list(dict.fromkeys(catalog_ids + COMMON_MODELS))
            current_model = st.session_state.get(f"{prefix}_model_id", DEFAULT_MODEL)
            dropdown_opts = known_models + ["(Custom)"]
            default_idx = (
                known_models.index(current_model)
                if current_model in known_models
                else len(known_models)
            )
            chosen_model = st.selectbox(
                "Select Model",
                options=dropdown_opts,
                index=default_idx,
                key=f"{prefix}_select_model",
            )
            if chosen_model != "(Custom)":
                st.session_state[f"{prefix}_model_id"] = chosen_model

            model_id = st.text_input("Model ID", key=f"{prefix}_model_id")
            st.session_state[f"{prefix}_val_model_id"] = model_id

    return {
        "api_key": api_key.strip(),
        "agent_id": agent_id.strip(),
        "environment_id": environment_id.strip(),
        "model_id": model_id.strip(),
    }


def render_messages_result(
    prefix: str,
    result: MessagesRunResult,
    *,
    download_filename: str = "extracted.json",
) -> None:
    """Render structured JSON output from Messages API."""
    st.divider()
    st.subheader("Structured Output")

    if result.stop_reason == "max_tokens":
        st.warning("Output hit `max_tokens` and may be truncated. Increase Max output tokens.")
    elif result.stop_reason == "refusal":
        st.warning("Claude refused the request (`stop_reason='refusal'`).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", result.model)
    c2.metric("Input Tokens", result.input_tokens)
    c3.metric("Output Tokens", result.output_tokens)
    c4.metric("Elapsed", f"{result.elapsed_seconds:.1f}s")

    if result.schema_strategy_used:
        strategy_labels = {
            "output_config": "Strict `output_config.format`",
            "guided_json_fallback": "Guided JSON fallback (schema exceeded Anthropic grammar limit)",
            "guided_json": "Guided JSON + local validation",
        }
        label = strategy_labels.get(result.schema_strategy_used, result.schema_strategy_used)
        if result.validation_errors:
            st.warning(
                f"Strategy: {label} — Schema validation found {len(result.validation_errors)} issue(s):"
            )
            for verr in result.validation_errors:
                st.write(f"- `{verr}`")
        else:
            st.success(f"Strategy: {label} — Schema validation passed.")

    if result.parsed_json is not None:
        formatted = json.dumps(result.parsed_json, indent=2, ensure_ascii=False)
        st.download_button(
            label=f"Download {download_filename}",
            data=formatted.encode("utf-8"),
            file_name=download_filename,
            mime="application/json",
            key=f"{prefix}_dl_json_{result.message_id}",
        )
        st.json(result.parsed_json)
    elif result.reply:
        st.markdown(result.reply)
        st.download_button(
            label="Download response.md",
            data=result.reply.encode("utf-8"),
            file_name="response.md",
            mime="text/markdown",
            key=f"{prefix}_dl_md_{result.message_id}",
        )
    else:
        st.info("No text output was returned.")

    with st.expander("Request Details"):
        st.write(f"**Message ID:** `{result.message_id}`")
        st.write(f"**Stop reason:** `{result.stop_reason}`")
        if result.uploaded_files:
            st.write("**Uploaded files via Files API:**")
            for item in result.uploaded_files:
                st.write(
                    f"- `{item.filename}` (ID: `{item.file_id}`, {format_size(item.size_bytes)})"
                )


def _build_outputs_zip(output_files: Sequence[DownloadedOutput]) -> bytes:
    """Bundle generated output files into an in-memory ZIP archive."""
    buf = io.BytesIO()
    seen: dict[str, int] = {}
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for out in output_files:
            name = Path(out.filename).name or "output"
            if name in seen:
                seen[name] += 1
                p = Path(name)
                arcname = f"{p.stem}_{seen[name]}{p.suffix}"
            else:
                seen[name] = 0
                arcname = name
            zf.writestr(arcname, out.data)
    return buf.getvalue()


def render_agent_result(
    prefix: str,
    result: AgentRunResult,
    *,
    reply_filename: str = "response.md",
) -> None:
    """Render output and generated files from a Managed Agent run."""
    st.divider()
    st.subheader("Agent Output")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uploaded Documents", len(result.uploaded_files))
    c2.metric("Output Files", len(result.output_files))
    c3.metric("Elapsed Time", f"{result.elapsed_seconds:.1f}s")
    c4.metric(
        "Session Cost",
        f"${result.cost_usd:.2f}" if result.cost_usd is not None else "N/A",
    )

    if result.reply:
        st.markdown(result.reply)
        st.download_button(
            label=f"Download {reply_filename}",
            data=result.reply.encode("utf-8"),
            file_name=reply_filename,
            mime="text/markdown",
            key=f"{prefix}_dl_reply_{result.session_id}",
        )
    else:
        st.info("The agent returned no text message.")

    if result.output_files:
        head_l, head_r = st.columns([3, 1])
        head_l.subheader("Generated Output Files")
        head_r.download_button(
            label="Download All (.zip)",
            data=_build_outputs_zip(result.output_files),
            file_name="Agent_Output.zip",
            mime="application/zip",
            key=f"{prefix}_dl_all_{result.session_id}",
            use_container_width=True,
        )
        for out in result.output_files:
            col_l, col_r = st.columns([3, 1])
            col_l.write(f"**{out.filename}** ({format_size(out.size_bytes)})")
            col_r.download_button(
                label="Download",
                data=out.data,
                file_name=out.filename,
                mime=out.mime_type or "application/octet-stream",
                key=f"{prefix}_dl_file_{result.session_id}_{out.file_id}",
                use_container_width=True,
            )

            if out.mime_type.startswith("image/"):
                st.image(out.data, caption=out.filename)
            elif (
                out.mime_type.startswith("text/")
                or out.filename.lower().endswith((".md", ".txt", ".csv", ".json", ".py", ".log"))
            ) and len(out.data) <= 200_000:
                with st.expander(f"Preview {out.filename}"):
                    if out.filename.lower().endswith(".json"):
                        try:
                            st.json(json.loads(out.data.decode("utf-8", errors="replace")))
                            continue
                        except Exception:
                            pass
                    st.code(out.data.decode("utf-8", errors="replace"))

    with st.expander("Session & Upload Details"):
        st.write(f"**Session ID:** `{result.session_id}`")
        st.write(f"**Session Status:** `{'open (idle)' if result.session_open else 'archived'}`")
        st.write(f"**Stop reason:** `{result.stop_reason}`")
        st.write(f"**Turns completed:** `{len(result.turns) or 1}`")
        st.write("**Mounted input files:**")
        for item in result.uploaded_files:
            st.write(
                f"- `{item.filename}` -> `/mnt/session/uploads{item.mount_path}` "
                f"(ID: `{item.file_id}`, {format_size(item.size_bytes)})"
            )
        if result.tool_events:
            st.write("**Tool events:**")
            for ev in result.tool_events:
                st.write(f"- `{ev}`")

    if len(result.turns) > 1:
        with st.expander(f"Conversation History ({len(result.turns)} turns)", expanded=False):
            for idx, (turn_prompt, turn_reply) in enumerate(result.turns, start=1):
                st.markdown(f"**Turn {idx} — Prompt:**")
                st.code(turn_prompt)
                st.markdown(f"**Turn {idx} — Reply:**")
                st.markdown(turn_reply or "_(no text reply)_")
                if idx < len(result.turns):
                    st.divider()


def archive_previous_open_session(prefix: str, api_key: str) -> None:
    """Archive any previously open session for this tab before starting a new run."""
    prev: AgentRunResult | None = st.session_state.get(f"{prefix}_last_agent_result")
    if prev is not None and prev.session_open and api_key.strip():
        try:
            archive_agent_session(api_key.strip(), prev.session_id)
        except Exception:
            pass
        prev.session_open = False


def render_agent_followup_panel(
    prefix: str,
    result: AgentRunResult,
    *,
    api_key: str,
    auto_approve: bool = False,
) -> None:
    """Render interactive multi-turn follow-up refinement controls for an open session."""
    if not result.session_open:
        return

    st.divider()
    st.subheader("Interactive Multi-Turn Refinement")
    st.caption(
        f"Session `{result.session_id}` is open (`idle`). All uploaded files in "
        "`/mnt/session/uploads/` and prior outputs in `/mnt/session/outputs/` remain "
        "available for targeted edits."
    )

    followup_key = f"{prefix}_followup_prompt"
    if st.session_state.pop(f"{prefix}_clear_followup", False):
        st.session_state[followup_key] = ""

    followup_text = st.text_area(
        f"Follow-up edit instruction (Turn {len(result.turns) + 1})",
        key=followup_key,
        height=100,
        placeholder=(
            "e.g. Update class code 8810 payroll in result.json to 450000 and regenerate "
            "all outputs in /mnt/session/outputs/."
        ),
    )

    col_send, col_close = st.columns([3, 1])
    send_clicked = col_send.button(
        "Send Follow-up Refinement",
        type="primary",
        use_container_width=True,
        disabled=not api_key.strip(),
        key=f"{prefix}_send_followup_btn",
    )
    close_clicked = col_close.button(
        "Close & Archive Session",
        use_container_width=True,
        disabled=not api_key.strip(),
        key=f"{prefix}_close_session_btn",
    )

    if close_clicked:
        try:
            archive_agent_session(api_key.strip(), result.session_id)
            result.session_open = False
            st.session_state[f"{prefix}_last_agent_result"] = result
            st.rerun()
        except Exception as exc:
            st.error(f"Could not archive session: {exc}")

    if send_clicked:
        if not followup_text.strip():
            st.warning("Enter a follow-up edit instruction first.")
            return
        with st.status(
            f"Running Turn {len(result.turns) + 1} on session {result.session_id}...",
            expanded=True,
        ) as box:
            status_line = st.empty()
            tool_log_box = st.empty()
            live_reply_box = st.empty()
            chunks: list[str] = []
            tools: list[str] = []

            def on_status(msg: str) -> None:
                status_line.info(msg)

            def on_tool(msg: str) -> None:
                tools.append(msg)
                tool_log_box.caption("Tool activity: " + " | ".join(tools))

            def on_text(chunk: str) -> None:
                chunks.append(chunk)
                live_reply_box.markdown("".join(chunks))

            try:
                updated = continue_agent_session(
                    api_key=api_key.strip(),
                    session_id=result.session_id,
                    prompt=followup_text,
                    previous_result=result,
                    auto_approve=auto_approve,
                    on_status=on_status,
                    on_text=on_text,
                    on_tool_use=on_tool,
                )
                st.session_state[f"{prefix}_last_agent_result"] = updated
                st.session_state[f"{prefix}_clear_followup"] = True
                box.update(
                    label=f"Turn {len(updated.turns)} completed in {updated.elapsed_seconds:.1f}s",
                    state="complete",
                    expanded=False,
                )
                st.rerun()
            except (ValueError, RuntimeError, anthropic.APIError) as exc:
                box.update(label="Follow-up turn failed", state="error", expanded=True)
                st.error(f"Error: {exc}")


def _format_dt(dt: object) -> str:
    if dt is None:
        return "—"
    try:
        return dt.strftime("%Y-%m-%d %H:%M UTC")  # type: ignore[attr-defined]
    except Exception:
        return str(dt)


def render_agent_insights_panel(insights: AgentInsights) -> None:
    """Render total spend, metadata, and session insights for a Managed Agent."""
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Total Cost ({insights.currency})",
        f"${insights.total_cost_usd:.2f}",
        help=f"{insights.sessions_with_cost} of {insights.total_sessions} session(s) reported list_cost.",
    )
    k2.metric(
        "Sessions",
        insights.total_sessions,
        delta=f"{insights.active_sessions} active / {insights.archived_sessions} archived",
        delta_color="off",
    )
    total_tokens = (
        insights.total_input_tokens
        + insights.total_output_tokens
        + insights.total_cache_read_tokens
        + insights.total_cache_creation_tokens
    )
    k3.metric(
        "Total Tokens",
        f"{total_tokens:,}",
        help=(
            f"Input: {insights.total_input_tokens:,} | Output: {insights.total_output_tokens:,} | "
            f"Cache read: {insights.total_cache_read_tokens:,} | "
            f"Cache write: {insights.total_cache_creation_tokens:,}"
        ),
    )
    k4.metric(
        "Active Compute",
        f"{insights.total_active_seconds:.1f}s",
        help=f"Total elapsed session duration: {insights.total_duration_seconds:.1f}s",
    )

    st.subheader("Agent Information")
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.write(f"**Name:** {insights.name}")
        st.write(f"**Agent ID:** `{insights.agent_id}`")
        st.write(f"**Version:** `v{insights.version}`")
        status_label = "Archived" if insights.archived_at else "Active"
        st.write(f"**Status:** {status_label}")
        if insights.description:
            st.write(f"**Description:** {insights.description}")
    with info_col2:
        st.write(f"**Model:** `{insights.model_id or '—'}`")
        st.write(
            f"**Model Config:** effort=`{insights.effort or 'default'}`, "
            f"speed=`{insights.speed or 'standard'}`"
            + (f", geo=`{insights.inference_geo}`" if insights.inference_geo else "")
        )
        st.write(f"**Created:** {_format_dt(insights.created_at)}")
        st.write(f"**Last Updated:** {_format_dt(insights.updated_at)}")
        st.write(f"**System Prompt Size:** {insights.system_prompt_length:,} chars")

    c_t, c_s, c_m = st.columns(3)
    with c_t:
        st.write(f"**Tools ({len(insights.tools)})**")
        if insights.tools:
            for item in insights.tools:
                st.write(f"- `{item}`")
        else:
            st.caption("None configured")
    with c_s:
        st.write(f"**Skills ({len(insights.skills)})**")
        if insights.skills:
            for item in insights.skills:
                st.write(f"- `{item}`")
        else:
            st.caption("None configured")
    with c_m:
        st.write(f"**MCP Servers ({len(insights.mcp_servers)})**")
        if insights.mcp_servers:
            for item in insights.mcp_servers:
                st.write(f"- `{item}`")
        else:
            st.caption("None configured")

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Input Tokens", f"{insights.total_input_tokens:,}")
    t2.metric("Output Tokens", f"{insights.total_output_tokens:,}")
    t3.metric("Cache Read Tokens", f"{insights.total_cache_read_tokens:,}")
    t4.metric(
        "Server Web Calls",
        insights.web_search_requests + insights.web_fetch_requests,
        help=(
            f"web_search: {insights.web_search_requests}, "
            f"web_fetch: {insights.web_fetch_requests}"
        ),
    )

    if insights.sessions:
        st.subheader("Session Breakdown")
        header = (
            "| Session ID | Title | Status | Cost (USD) | Input | Output | Cache Read | Active (s) | Ver | Created |\n"
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        )
        lines = [header]
        for s in insights.sessions:
            safe_title = (s.title or "(untitled)").replace("|", "\\|")
            cost_str = f"${s.cost_usd:.2f}" if s.cost_usd is not None else "—"
            status_str = "archived" if s.archived else s.status
            ver_str = f"v{s.agent_version}" if s.agent_version is not None else "—"
            lines.append(
                f"| `{s.session_id}` | {safe_title} | {status_str} | {cost_str} | "
                f"{s.input_tokens:,} | {s.output_tokens:,} | {s.cache_read_tokens:,} | "
                f"{s.active_seconds:.1f} | {ver_str} | {_format_dt(s.created_at)} |"
            )
        st.markdown("\n".join(lines))

        cost_sessions = [s for s in reversed(insights.sessions) if s.cost_usd is not None]
        if cost_sessions:
            max_cost = max((s.cost_usd or 0.0) for s in cost_sessions) or 1.0
            with st.expander("Cost per session (chronological)", expanded=False):
                for s in cost_sessions:
                    val = s.cost_usd or 0.0
                    ratio = min(max(val / max_cost, 0.0), 1.0)
                    st.progress(
                        ratio,
                        text=f"{s.session_id} ({s.title or 'untitled'}): ${val:.2f}",
                    )
    else:
        st.info("No active or archived sessions found for this Agent ID.")

    st.caption(
        "Totals sum `usage.list_cost` across all active and archived sessions returned by "
        "`sessions.list(agent_id=..., include_archived=True)`. Previously deleted sessions "
        "are excluded by the API; new runs are archived so their spend remains tracked."
    )


def render_agent_insights_expander(prefix: str, *, api_key: str, agent_id: str) -> None:
    """Compact Agent Cost & Insights expander usable inside standalone ACORD/BUW tabs."""
    with st.expander("Agent Cost & Insights (defaults to .env AGENT_ID)", expanded=False):
        input_key = f"{prefix}_insights_agent_input"
        default_sig_key = f"{prefix}_insights_default_sig"
        if st.session_state.get(default_sig_key) != agent_id.strip():
            st.session_state[input_key] = agent_id.strip()
            st.session_state[default_sig_key] = agent_id.strip()

        col_id, col_btn = st.columns([3, 1])
        target_agent_id = col_id.text_input(
            "Agent ID",
            key=input_key,
            placeholder="agent_...",
            help=f"Defaults to .env AGENT_ID ({agent_id or 'not set'}).",
        ).strip()

        if not api_key.strip() or not target_agent_id:
            st.info("Set `ANTHROPIC_API_KEY` and enter an `AGENT_ID` to view agent cost and insights.")
            return

        cache_key = f"{prefix}_insights_data"
        sig_key = f"{prefix}_insights_sig"
        current_sig = (api_key.strip(), target_agent_id)

        if col_btn.button(
            "Get Cost Details",
            key=f"{prefix}_refresh_insights",
            use_container_width=True,
        ):
            try:
                with st.spinner(f"Fetching cost & insights for {target_agent_id}..."):
                    st.session_state[cache_key] = fetch_agent_insights(
                        api_key.strip(), target_agent_id
                    )
                    st.session_state[sig_key] = current_sig
            except Exception as exc:
                st.error(f"Could not fetch agent insights: {exc}")

        if st.session_state.get(sig_key) == current_sig and cache_key in st.session_state:
            render_agent_insights_panel(st.session_state[cache_key])
