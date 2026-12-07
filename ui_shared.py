"""Shared Streamlit UI helpers with strict per-tab session state isolation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import streamlit as st

from run_agent import (
    DEFAULT_MODEL,
    AgentRunResult,
    MessagesRunResult,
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


def init_tab_env_state(
    prefix: str,
    *,
    env_file: Path,
    env_prefix: str = "",
    fallback_env_files: Sequence[Path] = (),
    inherit_agent_from_fallback: bool = True,
) -> None:
    """Initialize isolated session_state credentials for a tab."""
    loaded_flag = f"{prefix}_config_loaded"
    if loaded_flag not in st.session_state:
        cfg = load_scoped_env(
            env_file,
            prefix=env_prefix,
            fallback_env_files=fallback_env_files,
            inherit_agent_from_fallback=inherit_agent_from_fallback,
        )
        st.session_state[f"{prefix}_api_key"] = cfg["api_key"]
        st.session_state[f"{prefix}_agent_id"] = cfg["agent_id"]
        st.session_state[f"{prefix}_environment_id"] = cfg["environment_id"]
        st.session_state[f"{prefix}_model_id"] = cfg["model"] or DEFAULT_MODEL
        st.session_state[f"{prefix}_env_source"] = cfg["env_source"]
        st.session_state[loaded_flag] = True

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
            st.session_state[f"{prefix}_api_key"] = cfg["api_key"]
            st.session_state[f"{prefix}_agent_id"] = cfg["agent_id"]
            st.session_state[f"{prefix}_environment_id"] = cfg["environment_id"]
            st.session_state[f"{prefix}_model_id"] = cfg["model"] or DEFAULT_MODEL
            st.success(f"Reloaded credentials for {prefix.upper()}.")

        api_key = st.text_input(
            "ANTHROPIC_API_KEY",
            key=f"{prefix}_api_key",
            type="password",
        )

        agent_id = st.session_state.get(f"{prefix}_agent_id", "")
        environment_id = st.session_state.get(f"{prefix}_environment_id", "")
        model_id = st.session_state.get(f"{prefix}_model_id", DEFAULT_MODEL)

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

            has_agent = bool(st.session_state.get(f"{prefix}_agent_id", "").strip())
            if col_m2.button(
                "Use Agent's Model",
                key=f"{prefix}_use_agent_model",
                disabled=not (api_key.strip() and has_agent),
                use_container_width=True,
            ):
                try:
                    detected = get_agent_model(
                        api_key.strip(), st.session_state[f"{prefix}_agent_id"].strip()
                    )
                    if detected:
                        st.session_state[f"{prefix}_model_id"] = detected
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


def render_agent_result(
    prefix: str,
    result: AgentRunResult,
    *,
    reply_filename: str = "response.md",
) -> None:
    """Render output and generated files from a Managed Agent run."""
    st.divider()
    st.subheader("Agent Output")

    c1, c2, c3 = st.columns(3)
    c1.metric("Uploaded Documents", len(result.uploaded_files))
    c2.metric("Output Files", len(result.output_files))
    c3.metric("Elapsed Time", f"{result.elapsed_seconds:.1f}s")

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
        st.subheader("Generated Output Files")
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
        st.write(f"**Stop reason:** `{result.stop_reason}`")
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
