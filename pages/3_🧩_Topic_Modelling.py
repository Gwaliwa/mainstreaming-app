# pages/4_🧩_Topics.py
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Topic Modelling • Clusters & Sentiment", page_icon="🧩", layout="wide")

import os, re, base64, io, unicodedata
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
import altair as alt

# ===== Optional ML deps (graceful fallbacks) =====
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    SK_OK = True
except Exception:
    SK_OK = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_OK = True
except Exception:
    VADER_OK = False

# Word export (falls back to .txt)
try:
    from docx import Document
    from docx.shared import Pt
    DOCX_OK = True
except Exception:
    DOCX_OK = False

# ====== Shared child-rights dimensions (to “align” topics) ======
DIMENSIONS = {
    "Leadership & Accountability": ["leadership","accountability","responsibility","mandate","governance","oversight","coordination","focal point"],
    "Policy & Strategy Integration": ["mainstream","integration","policy","strategy","planning","framework","guidance","standards","normative"],
    "Data & Evidence": ["data","evidence","indicators","baseline","monitoring","evaluation","M&E","assessment","research","survey"],
    "Participation & Inclusion": ["participation","consultation","engagement","inclusion","stakeholder","rights holder","adolescent","children"],
    "Resources & Capacities": ["budget","resources","financing","human resources","capacity","training","skills","tools","systems"],
    "Partnerships": ["partners","partnerships","civil society","government","private sector","UN","interagency","coordination"],
    "Monitoring, Reporting & Learning": ["monitoring","reporting","learning","lessons","results framework","logframe","performance","KPIs","dashboard"],
    "Safeguards / Do No Harm": ["safeguard","risk","mitigation","protection","do no harm","safety","complaint","grievance","incident"],
}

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
            <div style="font-weight:800; font-size:1.8rem; line-height:1.1;">Topic Modelling</div>
            <div style="font-size:0.95rem; opacity:0.85;">
              Cluster your analysis text and view simple sentiment per document.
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

    # Force org-wide policies to Global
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
    df = df[df["analysis_text"].str.len() > 50]  # minimal analyzable size
    return df

csv_path = st.session_state.get("consolidated_csv_path") or "consolidated.csv"
if not os.path.exists(csv_path):
    st.error("No consolidated data found. Please run **Normalize** first to create `consolidated.csv`.")
    st.stop()

_csv_mtime = os.path.getmtime(csv_path)
df_all = load_consolidated(csv_path, _csv_mtime)
if df_all.empty:
    st.warning("No analyzable text found.")
    st.stop()

# =================== SIDEBAR / FILTERS ===================
with st.sidebar:
    st.subheader("Filters")
    regions = ["All"] + sorted([x for x in df_all["unicef_region"].fillna("").unique().tolist() if x])
    years = ["All"] + sorted([x for x in df_all["year"].fillna("").unique().tolist() if x])
    region_f = st.selectbox("Region", regions, index=0)
    year_f = st.selectbox("Year", years, index=0)

    st.subheader("Topic settings")
    k = st.slider("Number of topics (k)", min_value=3, max_value=15, value=6, step=1)
    topn = st.slider("Top words per topic", min_value=5, max_value=15, value=8, step=1)
    use_semantic = st.checkbox("Use semantic embeddings (if available)", value=True)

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

# =================== EMBEDDINGS / CLUSTERING ===================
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

@st.cache_data(show_spinner=False)
def embed_docs(texts: List[str], use_semantic_flag: bool) -> Tuple[np.ndarray, str]:
    if use_semantic_flag and SentenceTransformer is not None:
        model, model_name = load_st_model()
        if model is not None:
            vecs = model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32), f"ST/{model_name}"
    # TF-IDF fallback (dense)
    if not SK_OK:
        raise RuntimeError("scikit-learn not available for TF-IDF fallback.")
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words="english")
    X = vec.fit_transform(texts).astype(np.float32)
    return X.toarray(), "TFIDF"

@st.cache_data(show_spinner=False)
def cluster_kmeans(X: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    if not SK_OK:
        raise RuntimeError("scikit-learn not available for clustering.")
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_
    return labels, centers

# ====== Topic words via TF-IDF over entire corpus, aggregated per cluster ======
@st.cache_data(show_spinner=False)
def topic_top_words(texts: List[str], labels: np.ndarray, topn: int) -> Dict[int, List[str]]:
    if not SK_OK:
        return {int(i): [] for i in np.unique(labels)}
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1,2), stop_words="english")
    X = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())
    words = {}
    for t in np.unique(labels):
        rows = (labels == t)
        # Sum TF-IDF rows in this cluster
        s = np.asarray(X[rows].sum(axis=0)).ravel()
        top_idx = s.argsort()[::-1][:topn]
        words[int(t)] = vocab[top_idx].tolist()
    return words

# ====== Align each topic to closest child-rights dimension ======
def _slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", " ", s).strip()
    return s

def align_topics_to_dimensions(centers: np.ndarray, rep: str) -> Dict[int, str]:
    """
    If we used SentenceTransformer (normalized embeddings), cosine via dot-product.
    If TF-IDF fallback, we build tiny “dimension” vectors from keywords and use cosine.
    """
    dim_labels = list(DIMENSIONS.keys())
    if rep.startswith("ST/"):
        # Build a short query sentence per dimension and embed it with the same model
        model, _ = load_st_model()
        queries = [f"{d}. Child-rights mainstreaming: {', '.join(DIMENSIONS[d][:6])}." for d in dim_labels]
        qv = model.encode(queries, normalize_embeddings=True)
        # cosine ≈ dot (since normalized)
        sims = centers @ qv.T  # (k x dim)
        best = sims.argmax(axis=1)
        return {int(i): dim_labels[int(j)] for i, j in enumerate(best)}
    else:
        # TF-IDF space: build a TF-IDF vectorizer on dimension keywords
        if not SK_OK:
            return {int(i): "—" for i in range(centers.shape[0])}
        vocab = sorted(set(sum(DIMENSIONS.values(), [])))
        # fake doc per dimension (keywords joined)
        dim_docs = [" ".join(DIMENSIONS[d]) for d in dim_labels]
        vec = TfidfVectorizer(vocabulary=vocab)
        D = vec.fit_transform(dim_docs).toarray().astype(np.float32)  # dims x |V|
        C = centers.astype(np.float32)
        # cosine
        def cos(a,b):
            a = a / (np.linalg.norm(a,axis=1,keepdims=True)+1e-8)
            b = b / (np.linalg.norm(b,axis=1,keepdims=True)+1e-8)
            return a @ b.T
        sims = cos(C, D)
        best = sims.argmax(axis=1)
        return {int(i): dim_labels[int(j)] for i, j in enumerate(best)}

# ====== Sentiment (proper -1..1) ======
def sentiment_scores(texts: List[str]) -> np.ndarray:
    if VADER_OK:
        sid = SentimentIntensityAnalyzer()
        vals = []
        for t in texts:
            c = float(sid.polarity_scores(t or "")["compound"])  # already in [-1,1]
            vals.append(c)
        return np.array(vals, dtype=np.float32)
    # Lightweight fallback: tiny lexicon
    pos = set("good well strong inclusive safe effective enable support improve increase protect empower accessible mainstream integrate".split())
    neg = set("risk harm barrier exclude weak fail delay gap grievance complaint incident unsafe".split())
    vals = []
    for t in texts:
        T = set(re.findall(r"[a-zA-Z]+", (t or "").lower()))
        p = len(T & pos); n = len(T & neg)
        score = (p - n) / max(1, p + n)  # [-1,1]
        vals.append(float(score))
    return np.array(vals, dtype=np.float32)

# =================== RUN MODEL ===================
texts = df["analysis_text"].tolist()
doc_meta = df[["doc_name","doc_type","country","unicef_region","year"]].reset_index(drop=True)

with st.spinner("Computing embeddings & clustering…"):
    X, rep = embed_docs(texts, use_semantic)
    labels, centers = cluster_kmeans(X, k)
    top_words = topic_top_words(texts, labels, topn)
    aligned = align_topics_to_dimensions(centers, rep)
    sent = sentiment_scores(texts)  # in [-1,1]

# Topic table
topics_df = pd.DataFrame({
    "topic_id": list(range(k)),
    "top_words": [", ".join(top_words.get(i, [])) for i in range(k)],
    "aligned_dimension": [aligned.get(i, "—") for i in range(k)],
})
st.markdown("### Topics")
st.dataframe(topics_df, use_container_width=True, hide_index=True)

# Documents by Topic
docs_df = doc_meta.copy()
docs_df["topic_id"] = labels
docs_df["topic_words"] = docs_df["topic_id"].apply(lambda i: ", ".join(top_words.get(int(i), [])))
docs_df["aligned_dimension"] = docs_df["topic_id"].apply(lambda i: aligned.get(int(i), "—"))
docs_df["sentiment"] = sent  # already [-1,1]

st.markdown("### Documents by Topic")
st.dataframe(docs_df[["doc_name","doc_type","country","unicef_region","year","topic_id","aligned_dimension","topic_words"]],
             use_container_width=True, hide_index=True)

# Bar: counts per topic
counts = docs_df.groupby(["topic_id","aligned_dimension"], as_index=False).size().rename(columns={"size":"docs"})
bar = alt.Chart(counts).mark_bar().encode(
    x=alt.X("docs:Q", title="Documents"),
    y=alt.Y("topic_id:N", sort="-x", title="Topic"),
    color=alt.Color("aligned_dimension:N", title="Aligned to"),
    tooltip=["topic_id","aligned_dimension","docs"]
).properties(height=300)
st.altair_chart(bar, use_container_width=True)

# Sentiment by Document (proper -1..1)
st.markdown("### Sentiment by Document (lexical score)")
scatter = alt.Chart(docs_df).mark_circle(size=80).encode(
    x=alt.X("sentiment:Q", scale=alt.Scale(domain=[-1,1]), title="Sentiment (−1 … 1)"),
    y=alt.Y("doc_name:N", sort="-x", title="Document"),
    color=alt.Color("topic_id:N", title="Topic"),
    tooltip=["doc_name","topic_id","aligned_dimension","sentiment"]
).properties(height=min(600, 22*len(docs_df)+80))
st.altair_chart(scatter, use_container_width=True)
st.caption("Note: VADER compound score shown. < 0 = negative, 0 ≈ neutral, > 0 = positive.")

# =================== DOWNLOADS (CSV + Word with narrative) ===================
def df_to_csv_bytes(df) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

def make_docx_bytes(title: str, subtitle: str, topics_df: pd.DataFrame, docs_df: pd.DataFrame) -> tuple[str, bytes]:
    # Narrative per topic (evidence-like)
    paragraphs = []
    for _, row in topics_df.iterrows():
        tid = int(row["topic_id"])
        words = row["top_words"]
        dim = row["aligned_dimension"]
        sub = docs_df[docs_df["topic_id"]==tid]
        avg_sent = sub["sentiment"].mean() if not sub.empty else 0.0
        examples = ", ".join(sub["doc_name"].head(3).tolist())
        paragraphs.append(
            f"• Topic {tid} ({dim}): {words}. Avg sentiment {avg_sent:+.2f}. Example docs: {examples or '—'}."
        )

    if not DOCX_OK:
        txt = title + "\n" + subtitle + "\n\n" + "\n".join(paragraphs) + "\n\n" + topics_df.to_csv(index=False) + "\n\n" + docs_df.to_csv(index=False)
        return "text/plain", txt.encode("utf-8")

    doc = Document()
    styles = doc.styles["Normal"].font
    styles.name = "Calibri"; styles.size = Pt(11)

    doc.add_heading(title, 0)
    doc.add_paragraph(subtitle)

    doc.add_heading("Topics (aligned to child-rights dimensions)", level=1)
    for p in paragraphs:
        doc.add_paragraph(p)

    # Table: topics
    doc.add_heading("Topics table", level=1)
    cols = ["topic_id","aligned_dimension","top_words"]
    t1 = doc.add_table(rows=1, cols=len(cols))
    for i,c in enumerate(cols): t1.rows[0].cells[i].text = c
    for _, r in topics_df[cols].iterrows():
        cells = t1.add_row().cells
        for i,c in enumerate(cols):
            cells[i].text = str(r[c])

    # Table: docs
    doc.add_heading("Documents by topic", level=1)
    cols2 = ["doc_name","doc_type","country","unicef_region","year","topic_id","aligned_dimension","sentiment"]
    t2 = doc.add_table(rows=1, cols=len(cols2))
    for i,c in enumerate(cols2): t2.rows[0].cells[i].text = c
    for _, r in docs_df[cols2].iterrows():
        cells = t2.add_row().cells
        for i,c in enumerate(cols2):
            cells[i].text = str(r[c])

    bio = io.BytesIO(); doc.save(bio)
    return "application/vnd.openxmlformats-officedocument.wordprocessingml.document", bio.getvalue()

def _slug(s: str, maxlen: int = 64) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii","ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s[:maxlen] or "file"

stream_name = "All"  # mixed by default; you can infer by doc_type if you want
region_name = region_f or "All"
year_name = year_f or "All"
file_stub = f"Topics-summary-{_slug(stream_name)}-{_slug(region_name)}-{_slug(year_name)}"

st.markdown("#### Downloads")
st.download_button(
    "Download CSV (topics)",
    data=df_to_csv_bytes(topics_df),
    file_name=f"{file_stub}-topics.csv",
    mime="text/csv"
)
st.download_button(
    "Download CSV (documents-by-topic)",
    data=df_to_csv_bytes(docs_df),
    file_name=f"{file_stub}-docs.csv",
    mime="text/csv"
)
mime, doc_bytes = make_docx_bytes(
    title="Topic Modelling Summary",
    subtitle=f"Region: {region_name} | Year: {year_name} | Rep: {rep}",
    topics_df=topics_df,
    docs_df=docs_df
)
st.download_button(
    "Download Word (with narrative)",
    data=doc_bytes,
    file_name=f"{file_stub}.docx" if DOCX_OK else f"{file_stub}.txt",
    mime=mime
)

# =================== FOOTNOTE ===================
st.caption(
    "Notes: Topics are unsupervised clusters of your analysis_text. "
    "We align each topic to child-rights dimensions using keyword/semantic similarity for interpretability. "
    "Sentiment uses VADER with a proper −1 (negative) to +1 (positive) scale; a lightweight fallback is used if VADER isn't installed."
)
