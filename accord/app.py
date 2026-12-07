r"""Standalone Streamlit entrypoint for the ACORD 130 environment.

Run:
    .\.venv\Scripts\python.exe -m streamlit run accord/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from accord.tab import render_accord_tab

st.set_page_config(
    page_title="ACORD 130 — Claude Document Extractor",
    page_icon="📋",
    layout="wide",
)

render_accord_tab()
