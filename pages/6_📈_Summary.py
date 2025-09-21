# pages/4_🧾_Summary.py
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Summary • Overview", page_icon="🧾", layout="wide")

import os, re, io, base64, datetime as dt, unicodedata
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import altair as alt

# =================== STYLE / HEADER ===================
def _load_css():
    css_path = Path(__file__).parent.parent / "assets" / "style.css"
    if css_path.exists():
        try:
            st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)
        except Exception:
            pass

def _header():
    logo_path = Path(__file__).parent.parent / "assets" / "unicef_logo.png"
    logo_b64 = ""
    if logo_path.exists():
        try:
            logo_b64 = base64.b64encode(logo_path.read_bytes()).decode("utf-8")
        except Exception:
            pass
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:16px; border-bottom:3px solid #1CABE2; padding:8px 0 12px;">
          {'<img src="data:image/png;base64,'+logo_b64+'" alt="UNICEF logo" style="height:72px; width:auto; display:block;" />' if logo_b64 else ''}
          <div style="display:flex; flex-direction:column; justify-content:center;">
            <div style="font-weight:800; font-size:1.8rem; line-height:1.1;">Summary</div>
            <div style="font-size:0.95rem; opacity:0.85;">
              High-level overview of your consolidated dataset with filters, KPIs, and quick visuals.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

_load_css(); _header()

# ─────────────────────────────────────────────────────────────
# Page-scoped session/caches clearing on upload (Summary only)
# ─────────────────────────────────────────────────────────────
SUMMARY_PREFIX = "summary_"   # namespace for this page's widget/state keys

def _summary_clear_session():
    """Clear only this page's Streamlit caches and namespaced session keys."""
    try:
        st.cache_data.clear()
    except Exception:
        pass
    try:
        st.cache_resource.clear()
    except Exception:
        pass
    for k in list(st.session_state.keys()):
        if k.startswith(SUMMARY_PREFIX):
            del st.session_state[k]

def _summary_save_uploaded_csv(uploaded) -> str:
    """Persist uploaded CSV and return its local path."""
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = uploads_dir / f"consolidated_{ts}.csv"
    out.write_bytes(uploaded.getbuffer())
    return str(out)

# =================== LOAD DATA ===================
@st.cache_data(show_spinner=False)
def load_consolidated(path: str, _key: float) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Ensure expected metadata columns exist
    for col in ["doc_name","provenance","doc_type","country","unicef_region","year"]:
        if col not in df.columns:
            df[col] = ""

    # Ensure analysis_text exists (Normalize should have created it)
    if "analysis_text" not in df.columns:
        if "Findings" in df.columns:
            df["analysis_text"] = df["Findings"].fillna("")
        elif "section_text" in df.columns:
            df["analysis_text"] = df["section_text"].fillna("")
        elif "full_text" in df.columns:
            df["analysis_text"] = df["full_text"].fillna("")
        else:
            df["analysis_text"] = ""

    # Normalize types
    for c in ["doc_name","provenance","doc_type","country","unicef_region"]:
        df[c] = df[c].astype(str).str.strip()

    # Normalize year if possible
    df["year"] = df["year"].astype(str).str.extract(r"(19[5-9]\d|20[0-3]\d)", expand=False)

    # Clean text
    df["analysis_text"] = df["analysis_text"].fillna("").astype(str)

    return df

# Current shared CSV path (set by Normalize/other pages or default)
csv_path = st.session_state.get("consolidated_csv_path") or "consolidated.csv"

# =================== SIDEBAR: Data source & upload ===================
with st.sidebar:
    st.subheader("Data source")
    st.caption(f"Current CSV: `{csv_path}`")
    up = st.file_uploader("Upload consolidated CSV", type=["csv"], key=f"{SUMMARY_PREFIX}uploader")
    if up is not None:
        try:
            new_path = _summary_save_uploaded_csv(up)
            st.session_state["consolidated_csv_path"] = new_path  # shared across pages
            st.toast("Uploaded new CSV. Reloading Summary with the new dataset…", icon="🔄")
            _summary_clear_session()  # clear only Summary caches & state
            st.rerun()
        except Exception as e:
            st.error(f"Upload failed: {e}")

# =================== LOAD (after potential upload) ===================
if not os.path.exists(csv_path):
    st.error("No consolidated data found. Please run **Normalize** first or upload a CSV.")
    st.stop()

_csv_mtime = os.path.getmtime(csv_path)
df_all = load_consolidated(csv_path, _csv_mtime)
if df_all.empty:
    st.warning("Consolidated file is empty. Please reconsolidate in **Normalize**.")
    st.stop()

# =================== FILTERS ===================
with st.sidebar:
    st.subheader("Filters")
    regions = ["All"] + sorted([r for r in df_all["unicef_region"].dropna().unique().tolist() if str(r).strip()])
    years   = ["All"] + sorted([y for y in df_all["year"].dropna().unique().tolist() if str(y).strip()])
    region_f = st.selectbox("Region", regions, index=0, key=f"{SUMMARY_PREFIX}region")
    year_f   = st.selectbox("Year", years, index=0, key=f"{SUMMARY_PREFIX}year")

def _apply_filters(df_in: pd.DataFrame, region: str, year: str) -> pd.DataFrame:
    out = df_in.copy()
    if region != "All":
        out = out[out["unicef_region"].astype(str) == region]
    if year != "All":
        out = out[out["year"].astype(str) == year]
    return out

df = _apply_filters(df_all, region_f, year_f)
if df.empty:
    st.info("No documents match the current filters.")
    st.stop()

# =================== KPIs ===================
def _chars(s: str) -> int:
    return len(s or "")

def _words(s: str) -> int:
    return len(re.findall(r"\w+(?:'\w+)?", s or ""))

n_docs     = int(df["doc_name"].nunique())
n_countries= int(df["country"].replace("", np.nan).dropna().nunique())
n_regions  = int(df["unicef_region"].replace("", np.nan).dropna().nunique())
tot_chars  = int(df["analysis_text"].map(_chars).sum())
tot_words  = int(df["analysis_text"].map(_words).sum())
avg_words  = int(round(df["analysis_text"].map(_words).replace(0, np.nan).mean() or 0))

l, r, r2 = st.columns([1.2,1,1])
with l:
    st.metric("Documents", n_docs)
    st.caption("Distinct `doc_name` values in current filters.")
with r:
    st.metric("Countries / Regions", f"{n_countries} / {n_regions}")
    st.caption("Distinct `country` and `unicef_region` values.")
with r2:
    st.metric("Total words / Avg per doc", f"{tot_words:,} / {avg_words:,}")
    st.caption("Approximate tokenized counts.")

# =================== VISUALS ===================
st.markdown("### Composition")

# Docs by region
by_region = (
    df.assign(_one=1)
      .groupby("unicef_region", as_index=False)["_one"].sum()
      .rename(columns={"_one":"count"})
      .sort_values("count", ascending=False)
)
if not by_region.empty:
    ch_reg = alt.Chart(by_region).mark_bar().encode(
        x=alt.X("count:Q", title="Documents"),
        y=alt.Y("unicef_region:N", sort="-x", title="Region"),
        tooltip=["unicef_region","count"]
    ).properties(height=min(320, 28*len(by_region)+60))
    st.altair_chart(ch_reg, use_container_width=True)
else:
    st.caption("No region info to chart.")

# Docs by year
by_year = (
    df.assign(_one=1)
      .groupby("year", as_index=False)["_one"].sum()
      .rename(columns={"_one":"count"})
      .sort_values("year")
)
if not by_year.empty:
    ch_year = alt.Chart(by_year).mark_line(point=True).encode(
        x=alt.X("year:N", title="Year"),
        y=alt.Y("count:Q", title="Documents"),
        tooltip=["year","count"]
    ).properties(height=260)
    st.altair_chart(ch_year, use_container_width=True)

# Text length distribution
lens = df[["doc_name","analysis_text"]].copy()
lens["words"] = lens["analysis_text"].map(_words)
if not lens.empty:
    ch_len = alt.Chart(lens).mark_bar().encode(
        x=alt.X("words:Q", bin=alt.Bin(maxbins=30), title="Words per document"),
        y=alt.Y("count()", title="Documents"),
        tooltip=[alt.Tooltip("count()", title="Docs")]
    ).properties(height=260)
    st.altair_chart(ch_len, use_container_width=True)

# =================== SAMPLE PREVIEW ===================
st.markdown("### Sample preview")
preview_cols = ["doc_name","doc_type","country","unicef_region","year","analysis_text"]
show = df[preview_cols].copy()
show["analysis_text"] = show["analysis_text"].str.slice(0, 600) + show["analysis_text"].str.slice(600, 601).apply(lambda x: "…" if isinstance(x, str) and x else "")
st.dataframe(show.rename(columns={
    "doc_name":"Document",
    "doc_type":"Type",
    "country":"Country",
    "unicef_region":"Region",
    "year":"Year",
    "analysis_text":"Analysis (preview)"
}), use_container_width=True, hide_index=True)

# =================== DOWNLOADS ===================
def _df_to_csv_bytes(df_: pd.DataFrame) -> bytes:
    return df_.to_csv(index=False).encode("utf-8")

st.markdown("### Downloads")
stub_region = region_f or "All"
stub_year   = year_f or "All"
ts = dt.datetime.now().strftime("%Y%m%d-%H%M")

st.download_button(
    "Download filtered dataset (CSV)",
    data=_df_to_csv_bytes(df),
    file_name=f"summary-filtered-{stub_region}-{stub_year}-{ts}.csv",
    mime="text/csv"
)

# =================== FOOTNOTE ===================
st.caption(
    "Uploading a CSV here clears only the **Summary** page’s caches and widget state; "
    "page navigation keeps your settings. The shared `consolidated_csv_path` is updated "
    "so other pages pick up the new dataset automatically."
)
