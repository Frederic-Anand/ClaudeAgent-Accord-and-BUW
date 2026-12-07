r"""Standalone Streamlit entrypoint for the BUW environment.

Run:
    .\.venv\Scripts\python.exe -m streamlit run buw/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from buw.tab import render_buw_tab

st.set_page_config(
    page_title="BUW — Business Underwriting Runner",
    page_icon="📑",
    layout="wide",
)

render_buw_tab()
