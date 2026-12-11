"""Agent Cost & Insights dashboard tab driven by .env AGENT_ID with custom lookup."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from run_agent import fetch_agent_insights, list_agents, load_scoped_env
from ui_shared import render_agent_insights_panel

ROOT_DIR = Path(__file__).resolve().parent


def _workspace_configs() -> dict[str, dict[str, str]]:
    buw_cfg = load_scoped_env(
        ROOT_DIR / "buw" / ".env",
        prefix="BUW_",
        fallback_env_files=(ROOT_DIR / ".env",),
        inherit_agent_from_fallback=False,
    )
    accord_cfg = load_scoped_env(
        ROOT_DIR / "accord" / ".env",
        prefix="ACCORD_",
        fallback_env_files=(ROOT_DIR / "Accord-130" / ".env", ROOT_DIR / ".env"),
        inherit_agent_from_fallback=True,
    )
    return {
        "BUW (buw/.env)": buw_cfg,
        "ACORD (accord/.env)": accord_cfg,
    }


def render_dashboard_tab() -> None:
    """Render the Agent Cost & Insights dashboard."""
    st.subheader("Agent Cost & Insights Dashboard")
    st.caption(
        "Defaults to the `AGENT_ID` from your `.env` file. Enter any `agent_...` ID below "
        "to inspect its total cost spent and agent details."
    )

    configs = _workspace_configs()
    source_options = list(configs.keys())
    default_index = 0 if configs["BUW (buw/.env)"]["agent_id"] else 1
    if not configs["BUW (buw/.env)"]["agent_id"] and not configs["ACORD (accord/.env)"]["agent_id"]:
        default_index = 0

    col_src, col_fetch_list = st.columns([3, 1])
    selected_source = col_src.selectbox(
        "Workspace .env source",
        options=source_options,
        index=default_index,
        key="dash_env_source",
    )
    cfg = configs[selected_source]
    env_api_key = cfg["api_key"]
    env_agent_id = cfg["agent_id"]

    # Sync editable inputs whenever the user switches workspace .env source or .env changes.
    source_sig = (selected_source, env_api_key, env_agent_id)
    if st.session_state.get("dash_source_sig") != source_sig:
        st.session_state["dash_api_key_input"] = env_api_key
        st.session_state["dash_agent_id_input"] = env_agent_id
        st.session_state["dash_source_sig"] = source_sig

    if col_fetch_list.button(
        "List Agents",
        use_container_width=True,
        key="dash_list_agents_btn",
        disabled=not st.session_state.get("dash_api_key_input", "").strip(),
        help="Fetch all agents from Claude Console so you can pick one.",
    ):
        try:
            with st.spinner("Loading agents from Claude Console..."):
                st.session_state["dash_agents_catalog"] = list_agents(
                    st.session_state["dash_api_key_input"].strip()
                )
        except Exception as exc:
            st.error(f"Could not list agents: {exc}")

    agents_catalog = st.session_state.get("dash_agents_catalog", [])
    if agents_catalog:
        agent_map = {
            f"{a['name']} ({a['id']})": str(a["id"]) for a in agents_catalog
        }
        picked_label = st.selectbox(
            "Pick from Console Agents (optional)",
            options=["(Keep entered Agent ID)"] + list(agent_map.keys()),
            key="dash_pick_agent_select",
        )
        if picked_label != "(Keep entered Agent ID)":
            st.session_state["dash_agent_id_input"] = agent_map[picked_label]

    c_agent, c_reset, c_go = st.columns([3, 1, 1])
    agent_id = c_agent.text_input(
        "Agent ID",
        key="dash_agent_id_input",
        placeholder="agent_...",
        help=f"Default from {cfg['env_source']}: {env_agent_id or '(not set)'}",
    )
    if c_reset.button(
        "Use .env ID",
        use_container_width=True,
        key="dash_reset_agent_btn",
        disabled=not env_agent_id,
    ):
        st.session_state["dash_agent_id_input"] = env_agent_id
        agent_id = env_agent_id

    force_refresh = c_go.button(
        "Get Cost Details",
        type="primary",
        use_container_width=True,
        key="dash_refresh_btn",
        disabled=not (st.session_state.get("dash_api_key_input", "").strip() and agent_id.strip()),
    )

    with st.expander("API Key (loaded from .env)", expanded=False):
        st.caption(f"Source: `{cfg['env_source']}` | Default `.env` Agent ID: `{env_agent_id or '(not set)'}`")
        api_key = st.text_input(
            "ANTHROPIC_API_KEY",
            type="password",
            key="dash_api_key_input",
        )

    api_key = st.session_state.get("dash_api_key_input", env_api_key).strip()
    agent_id = agent_id.strip()

    if not api_key or not agent_id:
        st.warning(
            "Enter an `AGENT_ID` above (or set `AGENT_ID` and `ANTHROPIC_API_KEY` in `buw/.env` / `accord/.env`)."
        )
        return

    cache_key = "dash_insights_cache"
    sig_key = "dash_insights_sig"
    current_sig = (api_key, agent_id)

    if force_refresh or st.session_state.get(sig_key) != current_sig:
        try:
            with st.spinner(f"Fetching cost & insights for {agent_id}..."):
                st.session_state[cache_key] = fetch_agent_insights(api_key, agent_id)
                st.session_state[sig_key] = current_sig
        except Exception as exc:
            st.error(f"Could not fetch agent insights for `{agent_id}`: {exc}")
            return

    insights = st.session_state.get(cache_key)
    if insights is not None:
        render_agent_insights_panel(insights)
