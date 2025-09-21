# pages/5_🔎_Keyword_Analysis.py
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Keyword Analysis • Exact & Semantic-ish", page_icon="🔎", layout="wide")

import os, re, base64, io, unicodedata, datetime as dt
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
import altair as alt

# ===== Optional deps (graceful fallbacks) =====
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_OK = True
except Exception:
    VADER_OK = False

# =================== PAGE-SCOPED RESET (upload-triggered only) ===================
def _clear_kw_session(reason: str = ""):
    """Clear caches and page-local UI state, then rerun. Used only after uploads."""
    try:
        st.cache_data.clear()
        st.cache_resource.clear()
    except Exception:
        pass
    # Drop page-local keys only (keep other pages intact)
    for k in list(st.session_state.keys()):
        if k.startswith("kw_"):
            st.session_state.pop(k, None)
    if reason:
        st.toast(f"Reloading Keyword Analysis (reason: {reason})", icon="🔄")
    st.rerun()

# =================== STYLE / HEADER ===================
def load_css():
    css_path = Path(__file__).parent.parent / "assets" / "style.css"
    if css_path.exists():
        try:
            st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)
        except Exception:
            pass

def header():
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
            <div style="font-weight:800; font-size:1.8rem; line-height:1.1;">Keyword Analysis</div>
            <div style="font-size:0.95rem; opacity:0.85;">
              Exact and semantic-ish counts by document for your analysis text.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

load_css(); header()

# =================== LOAD DATA ===================
@st.cache_data(show_spinner=False)
def load_consolidated(path: str, _key: float) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Ensure expected metadata columns exist
    for col in ["doc_name","doc_type","country","unicef_region","year"]:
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

    # Normalize year if possible
    df["year"] = df["year"].astype(str).str.extract(r"(19[5-9]\d|20[0-3]\d)", expand=False)

    # Force org-wide policies to Global (so region filter doesn’t hide them)
    orgwide_mask = (
        df["doc_type"].astype(str).str.lower().str.contains(
            r"(?:procedure|standard|policy|strategy|safeguard|guidance|brand|information management|communication|comms)",
            regex=True, na=False
        )
        | (df["country"].astype(str).str.strip() == "")
    )
    df.loc[orgwide_mask, "unicef_region"] = "Global"

    # Filter out rows with no text
    df["analysis_text"] = df["analysis_text"].fillna("").astype(str)
    return df[df["analysis_text"].str.len() > 50].reset_index(drop=True)

# =================== SIDEBAR: UPLOAD (clears this page only) + FILTERS ===================
with st.sidebar:
    st.subheader("Input")
    uploaded = st.file_uploader(
        "Upload consolidated CSV",
        type=["csv"],
        key="kw_uploader",
        help="Uploading here refreshes only the Keyword Analysis page (other pages stay intact)."
    )
    if uploaded is not None:
        try:
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            up_path = Path(f"consolidated_uploaded_{stamp}.csv")
            up_path.write_bytes(uploaded.getvalue())
            st.session_state["consolidated_csv_path"] = str(up_path)
            st.success(f"Uploaded and saved as: {up_path.name}")
            _clear_kw_session("new CSV uploaded")
        except Exception as e:
            st.error(f"Upload failed: {e}")

    st.markdown("---")
    st.subheader("Filters")

    # Current path (read-only display to avoid accidental resets)
    st.caption(f"Source: `{st.session_state.get('consolidated_csv_path') or 'consolidated.csv'}`")

    # Filters below
    # (Note: df_all is loaded *after* sidebar; we guard on existence later)
    region_f = st.selectbox("Region", ["All"], index=0, key="kw_region_placeholder")
    year_f   = st.selectbox("Year", ["All"], index=0, key="kw_year_placeholder")

    st.markdown("---")
    st.subheader("Keywords")
    kw_input = st.text_area("Enter keywords (comma-separated)", value="child, safeguarding, accessibility, KPIs, logframe", key="kw_kw_input")
    match_whole = st.checkbox("Match whole words (exact counts)", value=True, key="kw_whole")

    st.markdown("---")
    st.subheader("Semantic-ish settings")
    use_semantic = st.checkbox("Use semantic model if available", value=True, key="kw_use_sem")
    sim_threshold = st.slider("Similarity threshold", 0.10, 0.90, 0.55, 0.01,
                              help="Higher = stricter match. Only sentences above this are counted.",
                              key="kw_sim_thresh")
    max_hits_per_doc = st.slider("Max semantic snippets per doc", 1, 10, 3, 1, key="kw_max_hits")

# Load after potential upload
csv_path = st.session_state.get("consolidated_csv_path") or "consolidated.csv"
if not os.path.exists(csv_path):
    st.error("No consolidated data found. Please run **Normalize** first to create `consolidated.csv`, or upload a CSV here.")
    st.stop()

_csv_mtime = os.path.getmtime(csv_path)
df_all = load_consolidated(csv_path, _csv_mtime)
if df_all.empty:
    st.warning("No analyzable text found.")
    st.stop()

# Now that df_all is available, rebuild the real filter widgets with options (and keep previous selections if present)
with st.sidebar:
    # Re-render Region/Year with actual options, but keep state keys stable
    regions = ["All"] + sorted([x for x in df_all["unicef_region"].fillna("").unique().tolist() if x])
    years   = ["All"] + sorted([x for x in df_all["year"].fillna("").unique().tolist() if x])

    # Preserve prior values where possible
    prev_region = st.session_state.get("kw_region") or "All"
    prev_year   = st.session_state.get("kw_year") or "All"

    region_f = st.selectbox("Region", regions, index=(regions.index(prev_region) if prev_region in regions else 0), key="kw_region")
    year_f   = st.selectbox("Year", years, index=(years.index(prev_year) if prev_year in years else 0), key="kw_year")

def _apply_filters(df_in: pd.DataFrame, region: str, year: str) -> pd.DataFrame:
    out = df_in.copy()
    if region != "All":
        out = out[out["unicef_region"].astype(str).eq(region) | out["unicef_region"].astype(str).eq("Global")]
    if year != "All":
        out = out[out["year"].astype(str).eq(year)]
    return out

df = _apply_filters(df_all, region_f, year_f)
if df.empty:
    st.info("No documents match the current filters.")
    st.stop()

# ============== UTILITIES ==============
def split_sentences(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    sents = re.split(r"(?<=[\.!?])\s+", text.strip())
    return [s.strip() for s in sents if s.strip()]

def tri_sentence(sn: List[str], idx: int, max_chars: int = 550) -> str:
    lo = max(0, idx-1); hi = min(len(sn), idx+2)
    snippet = " ".join(sn[lo:hi]).strip()
    return snippet[:max_chars] + ("…" if len(snippet) > max_chars else "")

def vader_sentiment(text: str) -> float:
    if not text:
        return 0.0
    if VADER_OK:
        return float(SentimentIntensityAnalyzer().polarity_scores(text)["compound"])
    # tiny fallback lexicon for [-1,1]
    pos = set("good well strong inclusive safe effective enable support improve increase protect empower accessible mainstream integrate".split())
    neg = set("risk harm barrier exclude weak fail delay gap grievance complaint incident unsafe".split())
    toks = re.findall(r"[a-zA-Z]+", text.lower())
    p = sum(t in pos for t in toks); n = sum(t in neg for t in toks)
    return (p - n) / max(1, p + n)

# ============== EXACT MATCHING ==============
def exact_counts_for_doc(text: str, keywords: List[str], whole_word=True) -> Tuple[int, Dict[str,int], str, float]:
    sentences = split_sentences(text)
    text_l = text.lower()
    total = 0
    per_kw: Dict[str,int] = {}
    hit_idx = set()

    for kw in keywords:
        kw_clean = kw.strip()
        if not kw_clean:
            per_kw[kw] = 0
            continue
        pattern = rf"\b{re.escape(kw_clean.lower())}\b" if whole_word else re.escape(kw_clean.lower())
        cnt = len(re.findall(pattern, text_l))
        per_kw[kw_clean] = cnt
        total += cnt
        if cnt > 0:
            for i, s in enumerate(sentences):
                if re.search(pattern, s.lower()):
                    hit_idx.add(i)

    snippet = ""
    snippet_sent = 0.0
    if hit_idx:
        idx = sorted(hit_idx)[0]
        snippet = tri_sentence(sentences, idx)
        snippet_sent = vader_sentiment(snippet)

    return total, per_kw, snippet, snippet_sent

# ============== SEMANTIC-ISH MATCHING ==============
@st.cache_resource(show_spinner=False)
def load_st_model():
    if SentenceTransformer is None:
        return None, None
    for name in [
        "paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "all-MiniLM-L6-v2",
    ]:
        try:
            return SentenceTransformer(name), name
        except Exception:
            continue
    return None, None

def semantic_counts_for_doc(text: str, keywords: List[str], threshold: float, max_hits: int, use_sem: bool) -> Tuple[int, Dict[str,int], str, float]:
    sentences = split_sentences(text)
    if not sentences:
        return 0, {k:0 for k in keywords}, "", 0.0

    if use_sem and SentenceTransformer is not None:
        model, model_name = load_st_model()
    else:
        model, model_name = None, None

    # Fallback: no model → loose substring check
    if model is None:
        text_l = text.lower()
        per_kw = {k.strip(): (1 if k.strip().lower() in text_l else 0) for k in keywords}
        total = sum(per_kw.values())
        idx = 0
        for i, s in enumerate(sentences):
            for k in keywords:
                if k.strip().lower() in s.lower():
                    idx = i; break
            else:
                continue
            break
        snippet = tri_sentence(sentences, idx) if sentences else ""
        return total, per_kw, snippet, vader_sentiment(snippet)

    # True semantic-ish
    try:
        S = model.encode(sentences, normalize_embeddings=True)
        queries = [k.strip() for k in keywords if k.strip()]
        if not queries:
            return 0, {}, "", 0.0
        Q = model.encode(queries, normalize_embeddings=True)
        sims = S @ Q.T  # cosine (normalized)
        per_kw = {}
        hits = []
        for j, kw in enumerate(queries):
            mask = sims[:, j] >= threshold
            per_kw[kw] = int(mask.sum())
            for i in np.where(mask)[0]:
                hits.append((float(sims[i, j]), i))
        hits.sort(reverse=True)
        chosen, used = [], set()
        for score, i in hits:
            if i in used: continue
            chosen.append(tri_sentence(sentences, i))
            used.add(i)
            if len(chosen) >= max_hits: break
        snippet = " … ".join(chosen) if chosen else ""
        return int(sum(per_kw.values())), per_kw, snippet, vader_sentiment(snippet)
    except Exception:
        text_l = text.lower()
        per_kw = {k.strip(): (1 if k.strip().lower() in text_l else 0) for k in keywords}
        idx = 0
        for i, s in enumerate(sentences):
            for k in keywords:
                if k.strip().lower() in s.lower():
                    idx = i; break
            else:
                continue
            break
        snippet = tri_sentence(sentences, idx) if sentences else ""
        return sum(per_kw.values()), per_kw, snippet, vader_sentiment(snippet)

# ============== RUN ==============
keywords = [k.strip() for k in (kw_input or "").split(",")]
keywords = [k for k in keywords if k]

if not keywords:
    st.info("Enter at least one keyword above to begin.")
    st.stop()

rows_exact = []
rows_sem   = []

with st.spinner("Analyzing documents…"):
    for _, row in df.iterrows():
        meta = {
            "doc_name": row.get("doc_name",""),
            "doc_type": row.get("doc_type",""),
            "country": row.get("country",""),
            "unicef_region": row.get("unicef_region",""),
            "year": row.get("year",""),
        }
        text = str(row.get("analysis_text",""))

        # Exact
        e_total, e_per_kw, e_snip, e_snip_sent = exact_counts_for_doc(text, keywords, whole_word=match_whole)
        e_doc_sent = vader_sentiment(text)
        rows_exact.append({
            **meta,
            "exact_total_hits": e_total,
            "hits_by_keyword": "; ".join([f"{k}:{e_per_kw.get(k,0)}" for k in keywords]),
            "evidence_snippet": e_snip,                # 3-sentence window
            "sentiment_document": e_doc_sent,         # −1…1
            "sentiment_snippet": e_snip_sent,         # −1…1 (snippet only)
        })

        # Semantic-ish
        s_total, s_per_kw, s_snip, s_snip_sent = semantic_counts_for_doc(text, keywords, sim_threshold, max_hits_per_doc, use_semantic)
        s_doc_sent = e_doc_sent  # same document sentiment; computed once
        rows_sem.append({
            **meta,
            "semantic_total_hits": s_total,
            "hits_by_keyword": "; ".join([f"{k}:{s_per_kw.get(k,0)}" for k in keywords]),
            "evidence_snippet": s_snip,               # joined top 3-sentence windows (up to max_hits)
            "sentiment_document": s_doc_sent,        # −1…1
            "sentiment_snippet": s_snip_sent,        # −1…1
        })

exact_df = pd.DataFrame(rows_exact).sort_values("exact_total_hits", ascending=False)
sem_df   = pd.DataFrame(rows_sem).sort_values("semantic_total_hits", ascending=False)

# ============== DISPLAY ==============
st.markdown("### Exact counts")
st.dataframe(
    exact_df[["doc_name","doc_type","country","unicef_region","year",
              "exact_total_hits","hits_by_keyword","evidence_snippet",
              "sentiment_document","sentiment_snippet"]],
    use_container_width=True, hide_index=True
)

st.markdown("### Semantic-ish counts")
st.caption(f"Model: {'Sentence-Transformers' if (use_semantic and SentenceTransformer is not None) else 'fallback'} | Threshold ≥ {sim_threshold:.2f} | Max snippets per doc: {max_hits_per_doc}")
st.dataframe(
    sem_df[["doc_name","doc_type","country","unicef_region","year",
            "semantic_total_hits","hits_by_keyword","evidence_snippet",
            "sentiment_document","sentiment_snippet"]],
    use_container_width=True, hide_index=True
)

# Simple bars
c1, c2 = st.columns(2)
with c1:
    if not exact_df.empty:
        bar1 = alt.Chart(exact_df).mark_bar().encode(
            x=alt.X("exact_total_hits:Q", title="Exact hits"),
            y=alt.Y("doc_name:N", sort="-x"),
            tooltip=["doc_name","exact_total_hits"]
        ).properties(height=min(420, 22*len(exact_df)+60))
        st.altair_chart(bar1, use_container_width=True)
with c2:
    if not sem_df.empty:
        bar2 = alt.Chart(sem_df).mark_bar().encode(
            x=alt.X("semantic_total_hits:Q", title="Semantic-ish hits"),
            y=alt.Y("doc_name:N", sort="-x"),
            tooltip=["doc_name","semantic_total_hits"]
        ).properties(height=min(420, 22*len(sem_df)+60))
        st.altair_chart(bar2, use_container_width=True)

# ============== DOWNLOADS ==============
def df_to_csv_bytes(df) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

stub_region = region_f or "All"
stub_year   = year_f or "All"
kw_stub = "_".join([re.sub(r'[^A-Za-z0-9]+','',k) for k in keywords])[:40] or "keywords"

st.markdown("#### Downloads")
st.download_button(
    "Download CSV • Exact",
    data=df_to_csv_bytes(exact_df),
    file_name=f"KeywordExact-{stub_region}-{stub_year}-{kw_stub}.csv",
    mime="text/csv"
)
st.download_button(
    "Download CSV • Semantic-ish",
    data=df_to_csv_bytes(sem_df),
    file_name=f"KeywordSemantic-{stub_region}-{stub_year}-{kw_stub}.csv",
    mime="text/csv"
)

# =================== FOOTNOTE ===================
st.caption(
    "Notes: Uploading a CSV here refreshes only this page; navigating between pages does not reset this view. "
    "Exact counts use regex (whole word optional). Semantic-ish counts use sentence embeddings (if available) "
    "with a similarity threshold; each evidence snippet is a 3-sentence window (hit ± 1). "
    "Sentiment is proper −1…+1 (VADER or a small fallback lexicon)."
)
