import streamlit as st
import os
import pandas as pd  # kept for future use
from pathlib import Path
import base64

st.set_page_config(page_title="Criteria Assessment", page_icon="✅", layout="wide")

# Load UNICEF style sheet
with open("assets/style.css", "r") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------- Header (inline logo + text, flex-centered; also cache-proof via base64) ----------
def header():
    logo_path = Path(__file__).parent / "assets" / "unicef_logo.png"

    logo_b64 = ""
    if logo_path.exists():
        with open(logo_path, "rb") as f:
            logo_b64 = base64.b64encode(f.read()).decode("utf-8")
    else:
        st.warning(f"Logo not found at: {logo_path}")

    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:16px; border-bottom:3px solid #1CABE2; padding:8px 0 12px;">
          <img src="data:image/png;base64,{logo_b64}" alt="UNICEF logo" style="height:72px; width:auto; display:block;" />
          <div class="header-title" style="display:flex; flex-direction:column; justify-content:center;">
            <div class="title" style="font-weight:800; font-size:1.8rem; line-height:1.1;">Criteria Assessment</div>
            <div class="subtitle" style="font-size:0.95rem; opacity:0.85;">
              Assess the extent of child-rights mainstreaming across documents — CPDs, COARs/SARs, policies, and more.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Render header
header()

# ---------- Body ----------
st.markdown("## Welcome")
st.markdown(
    """
This app ingests PDFs/DOCX/TXT (scanned or not), consolidates content using **system** or **user-defined** headings, 
and lets you analyze **Findings** or **Full Document** text for ratings, topics, sentiment, keywords, and grounded summaries.

**How it works:**
1. **Normalize** — Upload files, pick provenance (internal/external), then choose Mode **A** (system headings), **B** (your headings), or leave blank for **Auto** (Findings only).
2. **Rating** — AI-lite judge (0–4) vs. SG criteria with strengths/gaps/actions.
3. **Topic Modelling** — Cluster your `analysis_text` into topics; view sentiment.
4. **Keyword Analysis** — Exact and semantic-ish counts by document.
5. **Findings Chat** — Quick extractive summaries grounded on your data.

Use the sidebar to navigate pages. All processing runs locally.
"""
)

st.markdown(
    '<div class="info-note">Tip: You can replace <span class="small-mono">assets/unicef_logo.png</span> with the official wordmark as needed.</div>',
    unsafe_allow_html=True
)

# Initialize session keys
for k, v in {
    "consolidated_mode": None,
    "consolidated_csv_path": None,
    "docs_count": 0,
    "analysis_column_name": "analysis_text",
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown("---")
st.markdown("**Get started:** go to the **Normalize** page.")
