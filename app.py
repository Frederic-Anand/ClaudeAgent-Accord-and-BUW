r"""Multi-tab Streamlit app with completely isolated ACORD and BUW environments.

Run combined UI:
    .\.venv\Scripts\python.exe -m streamlit run app.py

Or run either environment standalone:
    .\.venv\Scripts\python.exe -m streamlit run accord/app.py
    .\.venv\Scripts\python.exe -m streamlit run buw/app.py
"""

from __future__ import annotations

import streamlit as st

from accord.tab import render_accord_tab
from buw.tab import render_buw_tab

st.set_page_config(
    page_title="ClaudeConnect — ACORD & BUW",
    page_icon="📄",
    layout="wide",
)

st.title("ClaudeConnect — Document & Agent Workspaces")
st.caption(
    "Each tab runs with its own isolated environment file (`accord/.env` vs `buw/.env`), "
    "agent/model keys, schemas, document uploaders, and session state."
)

tab_accord, tab_buw = st.tabs(["ACORD (ACORD 130)", "BUW (Business Underwriting)"])

with tab_accord:
    render_accord_tab()

with tab_buw:
    render_buw_tab()
