# pages/5_💬_Findings_Chat.py
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Chat • Findings", page_icon="💬", layout="wide")

import os, re, base64, io, unicodedata, math, datetime as dt
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────
# Optional deps (graceful fallbacks)
# ─────────────────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

# TF-IDF / BM25
try:
    from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
    SK_OK = True
except Exception:
    SK_OK = False

try:
    from rank_bm25 import BM25Okapi
    BM25_OK = True
except Exception:
    BM25_OK = False

# Word export (falls back to .txt)
try:
    from docx import Document
    from docx.shared import Pt
    DOCX_OK = True
except Exception:
    DOCX_OK = False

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
            <div style="font-weight:800; font-size:1.8rem; line-height:1.1;">Chat</div>
            <div style="font-size:0.95rem; opacity:0.85;">
              Ask questions on your consolidated findings. Hybrid retrieval (semantic + keyword) with session-aware context.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

load_css(); header()

# =================== ENV / KNOBS ===================
def _env_true(name: str, default: str = "0") -> bool:
    return (os.getenv(name, default) or "").strip().lower() in {"1","true","yes","on"}

USE_SEMANTIC  = _env_true("CHAT_USE_SEMANTIC", "1")
ALPHA_DEFAULT = float(os.getenv("CHAT_ALPHA", "0.7"))  # semantic weight in blend

MIN_EVID_WORDS = 8   # skip heading-like lines; ensure evidence is long enough
MAX_PASS_LEN   = 600 # max chars per passage window

# =================== PAGE-SCOPED SESSION CLEARING ON UPLOAD ===================
CHAT_PREFIX = "chat_"

def _clear_chat_session():
    """Clear only this page's state + caches when a new dataset is uploaded."""
    try:
        st.cache_data.clear()
    except Exception:
        pass
    try:
        st.cache_resource.clear()
    except Exception:
        pass

    # Drop only page-local keys (keep other pages intact)
    for k in list(st.session_state.keys()):
        if k.startswith(CHAT_PREFIX) or k in {"chat_history", "last_q"}:
            del st.session_state[k]

def _save_uploaded_csv(uploaded) -> str:
    """Persist uploaded CSV to a stable path under ./uploads and return path."""
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    fname = f"consolidated_{ts}.csv"
    out_path = uploads_dir / fname
    out_path.write_bytes(uploaded.getbuffer())
    return str(out_path)

# =================== LOAD DATA ===================
@st.cache_data(show_spinner=False)
def load_consolidated(path: str, _key: float) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Ensure expected columns
    for col in ["doc_name","provenance","doc_type","country","unicef_region","year"]:
        if col not in df.columns:
            df[col] = ""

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

    # Trim region/country/doc_type
    df["unicef_region"] = df["unicef_region"].astype(str).str.strip()
    df["country"]       = df["country"].astype(str).str.strip()
    df["doc_type"]      = df["doc_type"].astype(str).str.strip()

    return df

# Determine current data source (session or default)
csv_path = st.session_state.get("consolidated_csv_path") or "consolidated.csv"

# =================== SIDEBAR: SOURCE + FILTERS + UPLOAD ===================
with st.sidebar:
    st.subheader("Data source")
    st.caption(f"Current CSV: `{csv_path}`")
    up = st.file_uploader("Upload consolidated CSV", type=["csv"], key=f"{CHAT_PREFIX}uploader")
    if up is not None:
        try:
            new_path = _save_uploaded_csv(up)
            st.session_state["consolidated_csv_path"] = new_path
            st.toast("Uploaded new CSV. Reloading chat with the new dataset…", icon="🔄")
            _clear_chat_session()
            st.rerun()
        except Exception as e:
            st.error(f"Upload failed: {e}")

# Guard for missing file
if not os.path.exists(csv_path):
    st.error("No consolidated data found. Please run **Normalize** first to create `consolidated.csv` or upload a CSV.")
    st.stop()

_csv_mtime = os.path.getmtime(csv_path)
df_all = load_consolidated(csv_path, _csv_mtime)
if df_all.empty:
    st.warning("Consolidated file is empty. Please reconsolidate in **Normalize** or upload another CSV.")
    st.stop()

with st.sidebar:
    st.subheader("Filters")
    regions = ["All"] + sorted([r for r in df_all["unicef_region"].dropna().astype(str).str.strip().unique() if r])
    years   = ["All"] + sorted([y for y in df_all["year"].dropna().astype(str).unique() if y])
    region_f = st.selectbox("Region", regions, index=0, key=f"{CHAT_PREFIX}region")
    year_f   = st.selectbox("Year", years, index=0, key=f"{CHAT_PREFIX}year")

    st.subheader("Retrieval settings")
    use_semantic = st.checkbox("Semantic encoder (if available)", value=USE_SEMANTIC, key=f"{CHAT_PREFIX}use_sem")
    alpha = st.slider("Blend: semantic vs keyword", min_value=0.0, max_value=1.0,
                      value=ALPHA_DEFAULT, step=0.05, key=f"{CHAT_PREFIX}alpha")
    top_k = st.slider("Results", min_value=3, max_value=20, value=8, step=1, key=f"{CHAT_PREFIX}topk")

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

# =================== PASSAGE SPLITTING ===================
def _looks_like_heading(s: str) -> bool:
    t = (s or "").strip()
    if not t: return True
    if len(t.split()) <= 4: return True
    lt = t.lower()
    if re.search(r"\b(page|figure|fig\.?|table|annex|appendix)\s*\d+\b", lt): return True
    tail = t[:-1] if t.endswith(".") else t
    if re.search(r"(\b\d+(\.\d+)*\b)$", tail): return True
    letters = [ch for ch in t if ch.isalpha()]
    if letters and (sum(ch.isupper() for ch in letters) / len(letters) > 0.85):
        return True
    return False

def _is_valid_evidence(s: str) -> bool:
    t = (s or "").strip()
    if len(t.split()) < MIN_EVID_WORDS: return False
    if _looks_like_heading(t): return False
    return True

def _split_sentences(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    text = re.sub(r"-\n(?=\w)", "", text)
    text = re.sub(r"\n{1,}", " ", text)
    text = unicodedata.normalize("NFKC", text)
    sents = re.split(r"(?<=[\.!?])\s+", text.strip())
    keep = [s.strip() for s in sents if len(s.strip()) >= 12]
    return keep

def _chunk_passages(text: str) -> List[str]:
    sents = [s for s in _split_sentences(text) if _is_valid_evidence(s)]
    if not sents: return []
    chunks = []
    cur = ""
    for s in sents:
        if len(cur) + 1 + len(s) <= MAX_PASS_LEN:
            cur = (cur + " " + s).strip()
        else:
            if cur: chunks.append(cur)
            cur = s
    if cur: chunks.append(cur)
    # Safety: if still very short, merge pairs
    if all(len(c.split()) < MIN_EVID_WORDS for c in chunks) and len(chunks) > 1:
        merged = []
        buf = ""
        for c in chunks:
            if len((buf + " " + c).split()) < MIN_EVID_WORDS:
                buf = (buf + " " + c).strip()
            else:
                if buf: merged.append(buf); buf = ""
                merged.append(c)
        if buf: merged.append(buf)
        chunks = merged
    return chunks

# Build passage frame
@st.cache_data(show_spinner=False)
def build_passages(df_like: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df_like.iterrows():
        doc = str(r.get("doc_name",""))
        txt = str(r.get("analysis_text",""))
        for p in _chunk_passages(txt):
            rows.append({
                "doc_name": doc,
                "passage": p,
                "doc_type": str(r.get("doc_type","")),
                "country": str(r.get("country","")),
                "unicef_region": str(r.get("unicef_region","")),
                "year": str(r.get("year","")),
            })
    return pd.DataFrame(rows)

passages_df = build_passages(df)
if passages_df.empty:
    st.warning("No valid evidence-length passages after filtering. Try different filters or ensure `analysis_text` exists.")
    st.stop()

# =================== ENCODERS & VECTORIZERS ===================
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
            m = SentenceTransformer(name)
            return m, f"ST/{name}"
        except Exception:
            continue
    return None, None

@st.cache_data(show_spinner=False)
def fit_tfidf(passages: List[str]):
    if not SK_OK:
        return None, None
    stops = list(ENGLISH_STOP_WORDS)
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words=stops)
    X = vec.fit_transform(passages).astype(np.float32)
    return vec, X

@st.cache_data(show_spinner=False)
def fit_bm25(passages: List[str]):
    if not BM25_OK:
        return None
    tokenized = [re.findall(r"[a-zA-Z][a-zA-Z\-]+", p.lower()) for p in passages]
    return BM25Okapi(tokenized)

# NOTE (FIX): Use leading underscores for unhashable model objects inside cached fns
@st.cache_data(show_spinner=False)
def vectorize_corpus(_rep_obj, rep_name: str, passages: Tuple[str, ...]) -> np.ndarray:
    if _rep_obj is None:
        return np.zeros((0,0), dtype=np.float32)
    emb = _rep_obj.encode(list(passages), normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)

@st.cache_data(show_spinner=False)
def vectorize_query(query: str, _rep_obj, rep_name: str) -> np.ndarray:
    if _rep_obj is None:
        return np.zeros((0,), dtype=np.float32)
    qv = _rep_obj.encode([query], normalize_embeddings=True)[0]
    return qv.astype(np.float32)

# Prepare representers
rep_obj, rep_name = (None, "TFIDF")
if st.session_state.get(f"{CHAT_PREFIX}use_sem", USE_SEMANTIC) and SentenceTransformer is not None:
    rep_obj, rep_name = load_st_model()
use_sem_ok = (rep_obj is not None)

# Pre-compute vectors / indexes
pass_list = passages_df["passage"].tolist()
tfidf_vec, X_tfidf = fit_tfidf(pass_list) if SK_OK else (None, None)
bm25_idx = fit_bm25(pass_list) if BM25_OK else None
X_sem = vectorize_corpus(rep_obj, rep_name, tuple(pass_list)) if use_sem_ok else None

# =================== RETRIEVAL ===================
def keyword_scores(query: str) -> np.ndarray:
    # BM25 (preferred) → TF-IDF → zeros
    if bm25_idx is not None:
        toks = re.findall(r"[a-zA-Z][a-zA-Z\-]+", (query or "").lower())
        s = bm25_idx.get_scores(toks)
        s = np.asarray(s, dtype=np.float32)
        if s.size:
            s = (s - s.min()) / (s.max() - s.min() + 1e-8)
        return s
    if tfidf_vec is not None and X_tfidf is not None:
        q = tfidf_vec.transform([query]).astype(np.float32)
        num = (X_tfidf @ q.T).toarray().ravel()
        denom = (np.linalg.norm(X_tfidf.toarray(), axis=1) + 1e-8) * (np.linalg.norm(q.toarray()) + 1e-8)
        s = num / denom
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        if s.size:
            s = (s - s.min()) / (s.max() - s.min() + 1e-8)
        return s.astype(np.float32)
    return np.zeros(len(pass_list), dtype=np.float32)

def semantic_scores(query: str) -> np.ndarray:
    if not use_sem_ok or X_sem is None or X_sem.size == 0:
        return np.zeros(len(pass_list), dtype=np.float32)
    qv = vectorize_query(query, rep_obj, rep_name)
    s = (X_sem @ qv)  # cosine because embeddings normalized
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    return s.astype(np.float32)

def blended_retrieve(query: str, k: int, alpha_sem: float,
                     history: List[Dict[str,str]] | None = None) -> pd.DataFrame:
    # Session-aware expansion: append last 2 questions lightly
    augment = ""
    if history:
        prev_qs = [h["user"] for h in history if "user" in h][-2:]
        if prev_qs:
            augment = " ".join(prev_qs)
    q_full = (query or "").strip()
    if augment:
        q_full = f"{q_full}. Related context: {augment}"

    s_kw  = keyword_scores(q_full)
    s_sem = semantic_scores(q_full)
    s = (alpha_sem * s_sem) + ((1.0 - alpha_sem) * s_kw)

    idx = np.argsort(-s)[:k]
    out = passages_df.iloc[idx].copy().reset_index(drop=True)
    out["score"] = s[idx]
    return out

# =================== SMART ACTIONS (lightweight, rule-based)
ACTION_LIBRARY = [
    (r"\bdata|disaggregat|indicator|baseline|monitor|evaluat|M&E\b", "Define/verify disaggregated child-rights indicators and ensure a simple tracker captures baselines and targets."),
    (r"\bparticipat|consult|adolescent|youth|child[-\s]?friendly\b", "Schedule structured consultations with children/adolescents and document how feedback changes decisions."),
    (r"\bsafeguard|do\s+no\s+harm|complaint|grievance|incident|PSEA\b", "Review and resource safeguarding & complaints mechanisms; verify reporting and follow-up are in place."),
    (r"\bbudget|resource|financ|PF4C|costed\b", "Ring-fence budget lines and assign responsible units for child-rights mainstreaming activities."),
    (r"\bcluster|humanitarian|HNO|HRP|contingency|preparedness|surge\b", "Integrate child-rights mainstreaming milestones into HNO/HRP and preparedness plans with clear ownership."),
    (r"\bgovernance|oversight|accountab|focal\s+point|ToR\b", "Designate a senior focal point with ToR and quarterly oversight to track mainstreaming progress."),
]

def suggest_actions(evidence_list: List[str], max_actions: int = 3) -> List[str]:
    txt = " ".join(evidence_list).lower()
    hits = []
    for patt, rec in ACTION_LIBRARY:
        if re.search(patt, txt):
            hits.append(rec)
    # Deduplicate while preserving order
    seen = set(); picked = []
    for r in hits:
        if r not in seen:
            picked.append(r); seen.add(r)
        if len(picked) >= max_actions:
            break
    if not picked:
        picked = [
            "Clarify ownership and timelines for at most three child-rights mainstreaming actions within the next quarter.",
            "Capture one indicator per action (baseline, target) and add to a simple tracker.",
            "Plan a mini-review in 8–12 weeks to document progress and lessons.",
        ]
    return picked

# =================== SESSION STATE (chat log) ===================
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []  # list of {"user":..., "assistant":..., "ctx": DataFrame}

def add_history(user_q: str, assistant_a: str, ctx_df: pd.DataFrame):
    st.session_state["chat_history"].append({
        "user": user_q, "assistant": assistant_a,
        "ctx": ctx_df[["doc_name","passage","score"]].copy()
    })

# =================== CHAT UI ===================
st.markdown("### Ask a question")
q = st.text_input(
    "Question",
    value=st.session_state.get("last_q",""),
    placeholder="e.g., What evidence shows participation mechanisms for adolescents?",
    key=f"{CHAT_PREFIX}qbox"
)
col_btns = st.columns([1,1,6])
with col_btns[0]:
    ask = st.button("Search", type="primary", key=f"{CHAT_PREFIX}ask")
with col_btns[1]:
    if st.button("New chat", key=f"{CHAT_PREFIX}new"):
        st.session_state["chat_history"] = []
        st.session_state["last_q"] = ""
        st.experimental_rerun()

# Display history
if st.session_state["chat_history"]:
    st.markdown("#### Conversation")
    for turn in st.session_state["chat_history"]:
        st.markdown(f"**You:** {turn['user']}")
        st.markdown(f"**Assistant:** {turn['assistant']}")
        with st.expander("Show evidence used", expanded=False):
            show = turn["ctx"].copy()
            show["score"] = show["score"].round(3)
            st.dataframe(show, hide_index=True, width='stretch')

# On search
if ask and q.strip():
    st.session_state["last_q"] = q
    with st.spinner("Retrieving evidence…"):
        ctx = blended_retrieve(q, st.session_state.get(f"{CHAT_PREFIX}topk", 8),
                               st.session_state.get(f"{CHAT_PREFIX}alpha", ALPHA_DEFAULT),
                               st.session_state["chat_history"])
        top_snips = ctx.sort_values("score", ascending=False).head(3)["passage"].tolist()
        answer = "Here’s what your documents say:\n\n" + "\n\n".join([f"• {s}" for s in top_snips])
        actions = suggest_actions(top_snips, 3)
        add_history(q, answer, ctx)

    st.markdown("### Answer (draft)")
    st.write(answer)
    with st.expander("Evidence (top results)", expanded=True):
        show = ctx.copy()
        show["score"] = show["score"].round(3)
        st.dataframe(
            show[["doc_name","country","unicef_region","year","score","passage"]],
            hide_index=True, width='stretch'
        )

    st.markdown("#### Smart actions (based on the evidence)")
    for a in actions:
        st.markdown(f"- {a}")

# =================== EXPORT CHAT ===================
def chat_to_docx_bytes(history: List[Dict[str,Any]]) -> tuple[str, bytes]:
    if not DOCX_OK:
        lines = []
        for i, t in enumerate(history, 1):
            lines.append(f"Q{i}: {t['user']}")
            lines.append(f"A{i}: {t['assistant']}")
            lines.append("Evidence:")
            for _, r in t["ctx"].iterrows():
                lines.append(f"  - {r['doc_name']}: {r['passage']}")
            lines.append("")
        return "text/plain", ("\n".join(lines)).encode("utf-8")

    doc = Document()
    styles = doc.styles["Normal"].font
    styles.name = "Calibri"; styles.size = Pt(11)
    doc.add_heading("Findings Chat — Transcript", 0)
    for i, t in enumerate(history, 1):
        doc.add_heading(f"Turn {i}", level=1)
        doc.add_paragraph(f"Q{i}: {t['user']}")
        doc.add_paragraph(f"A{i}: {t['assistant']}")
        doc.add_paragraph("Evidence used:")
        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "Document"
        table.rows[0].cells[1].text = "Passage"
        for _, r in t["ctx"].iterrows():
            cells = table.add_row().cells
            cells[0].text = str(r["doc_name"])
            cells[1].text = str(r["passage"])
    bio = io.BytesIO(); doc.save(bio)
    return "application/vnd.openxmlformats-officedocument.wordprocessingml.document", bio.getvalue()

st.markdown("---")
exp = st.expander("Export", expanded=False)
with exp:
    if st.session_state["chat_history"]:
        mime, blob = chat_to_docx_bytes(st.session_state["chat_history"])
        fname = "Findings-Chat-Transcript.docx" if mime.startswith("application/vnd") else "Findings-Chat-Transcript.txt"
        st.download_button("Download transcript", data=blob, file_name=fname, mime=mime)
    else:
        st.caption("No conversation yet.")

# =================== FOOTNOTE ===================
st.caption(
    "Notes: Retrieval blends semantic (if available) and keyword/BM25 signals. "
    "Evidence snippets are filtered to avoid headings (≥8 words). "
    "Session-aware search lightly expands queries using your last turns. "
    "Upload a new CSV to reload this page only; rotating between pages keeps your chat settings."
)
