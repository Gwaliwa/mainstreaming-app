# pages/3_🧩_Topic_Modelling.py
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Topic Modelling • Clusters", page_icon="🧩", layout="wide")

import os, re, io, unicodedata, datetime as dt
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import altair as alt

# ---- Optional heavy bits (loaded lazily & guarded) ----
try:
    from sentence_transformers import SentenceTransformer  # optional
except Exception:
    SentenceTransformer = None

# ==========================
# Config / constants
# ==========================
DEFAULT_INPUT = "consolidated.csv"  # expected from Normalize page
MAX_TOP_TERMS = 12

# ==========================
# Small helper to clear just this page's session/caches
# ==========================
def _clear_tm_session(reason: str = ""):
    # Clear caches used on this page only (safe across the app)
    try:
        st.cache_data.clear()      # clears @st.cache_data on this page
        st.cache_resource.clear()  # clears @st.cache_resource on this page
    except Exception:
        pass
    # Drop local UI state keys if any were set in this page
    for k in list(st.session_state.keys()):
        if k.startswith("tm_") or k in {"tm_class_field"}:
            st.session_state.pop(k, None)
    if reason:
        st.toast(f"Reloading Topic Modelling (reason: {reason})", icon="🔄")
    st.rerun()

# ==========================
# Utilities
# ==========================
def _slug(s: str, maxlen: int = 64) -> str:
    s = unicodedata.normalize("NFKD", (s or "")).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s[:maxlen] or "file"

def _looks_like_heading(s: str) -> bool:
    t = (s or "").strip()
    if not t: return True
    if len(t.split()) <= 4: return True
    lt = t.lower()
    if re.search(r"\b(page|figure|fig\.?|table|annex|appendix)\s*\d+\b", lt):
        return True
    tail = t[:-1] if t.endswith(".") else t
    if re.search(r"(\b\d+(\.\d+)*\b)$", tail):
        return True
    letters = [ch for ch in t if ch.isalpha()]
    if letters and (sum(ch.isupper() for ch in letters) / len(letters) > 0.85):
        return True
    return False

def _split_sentences(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    text = re.sub(r"-\n(?=\w)", "", text)        # un-hyphenate
    text = re.sub(r"\n{1,}", " ", text)          # collapse singles
    text = unicodedata.normalize("NFKC", text)
    sents = re.split(r"(?<=[\.!?])\s+", text.strip())
    keep = [s.strip() for s in sents if len(s.strip()) >= 12 and not _looks_like_heading(s)]
    if len(keep) < 10 and len(sents) >= 10:
        keep = [s.strip() for s in sents if len(s.strip()) >= 12]
    return keep

def _chunk_text(text: str, min_words: int = 80, max_words: int = 180) -> List[str]:
    """Word-bucket chunker to get multiple samples from a single file (robust to tables)."""
    tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", text or "", flags=re.UNICODE)
    chunks, cur = [], []
    alpha = 0
    for tok in tokens:
        cur.append(tok)
        if tok.isalpha():
            alpha += 1
        if tok in {".", "!", "?"} and alpha >= min_words:
            chunks.append(" ".join(cur).strip()); cur=[]; alpha=0
        elif alpha >= max_words:
            chunks.append(" ".join(cur).strip()); cur=[]; alpha=0
    if cur:
        chunks.append(" ".join(cur).strip())
    chunks = [c for c in chunks if len(c.split()) >= max(12, min_words // 2)]
    if not chunks:
        # Fallback: sentence blocks
        sents = _split_sentences(text)
        block, blocks, wc = [], [], 0
        for s in sents:
            w = len(s.split())
            if wc + w > max_words and block:
                blocks.append(" ".join(block)); block = [s]; wc = w
            else:
                block.append(s); wc += w
        if block:
            blocks.append(" ".join(block))
        chunks = [b for b in blocks if len(b.split()) >= max(12, min_words // 2)]
    return chunks or ([text.strip()] if text.strip() else [])

def _effective_k(n_samples: int, requested_k: int) -> int:
    if n_samples <= 0: return 0
    return max(1, min(int(requested_k), int(n_samples)))

# ==========================
# Data loading
# ==========================
@st.cache_data(show_spinner=False)
def load_consolidated(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    # Expected columns (fill if missing)
    for col in ["doc_name","country","unicef_region","year"]:
        if col not in df.columns: df[col] = ""
    # Choose text column
    if "analysis_text" in df.columns:
        pass
    elif "Findings" in df.columns:
        df = df.rename(columns={"Findings":"analysis_text"})
    elif "section_text" in df.columns:
        df = df.rename(columns={"section_text":"analysis_text"})
    elif "full_text" in df.columns:
        df = df.rename(columns={"full_text":"analysis_text"})
    else:
        df["analysis_text"] = ""
    df["analysis_text"] = df["analysis_text"].fillna("").astype(str)
    df["doc_name"] = df.get("doc_name", "").astype(str)
    return df

# ==========================
# Vectorization
# ==========================
@st.cache_data(show_spinner=False)
def vectorize_tfidf(texts: List[str], max_features: int = 5000):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            analyzer="word",
            ngram_range=(1,2),
            min_df=1,
            max_df=0.95,
            max_features=max_features
        )
        X = vec.fit_transform(texts)
        return X, vec, None
    except Exception as e:
        return None, None, str(e)

@st.cache_resource(show_spinner=False)
def _get_st_model():
    if SentenceTransformer is None:
        return None, None
    for name in [
        "paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "all-MiniLM-L6-v2",
    ]:
        try:
            m = SentenceTransformer(name)
            return m, name
        except Exception:
            continue
    return None, None

@st.cache_data(show_spinner=False)
def vectorize_embeddings(texts: List[str]):
    """Returns dense np.ndarray [n, d] or empty array if model unavailable."""
    model, name = _get_st_model()
    if model is None or not texts:
        return np.empty((0,0), dtype=np.float32)
    try:
        emb = model.encode(texts, normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)
    except Exception:
        return np.empty((0,0), dtype=np.float32)

# ==========================
# Clustering (safe K-Means)
# ==========================
# IMPORTANT: Do NOT cache the sparse matrix to avoid UnhashableParamError.
def cluster_kmeans(X, k: int, random_state: int = 42):
    """
    Safe K-Means wrapper:
    - clamps k to n_samples
    - short-circuits for k <= 1 or n_samples <= 1
    Returns: labels (n,), centers (k,d), k_used
    """
    import numpy as np
    try:
        from sklearn.cluster import KMeans
    except Exception:
        # If sklearn isn't available, mock a single cluster
        n_samples = int(getattr(X, "shape", [0])[0] if X is not None else 0)
        n_feats = int(getattr(X, "shape", [0,0])[1] if X is not None else 0)
        labels = np.zeros(n_samples, dtype=int)
        centers = np.zeros((1, n_feats), dtype=float)
        return labels, centers, 1

    n_samples = int(getattr(X, "shape", [0])[0] if X is not None else 0)
    n_feats   = int(getattr(X, "shape", [0,0])[1] if X is not None else 0)
    k_eff = _effective_k(n_samples, int(k))

    if n_samples == 0 or k_eff == 0:
        return np.array([], dtype=int), np.empty((0, n_feats)), 0

    if n_samples <= 1 or k_eff == 1:
        labels = np.zeros(n_samples, dtype=int)
        try:
            center = np.asarray(X.mean(axis=0)).ravel()
            if center.size == 0 and n_feats > 0:
                center = np.zeros((n_feats,), dtype=float)
        except Exception:
            center = np.zeros((n_feats,), dtype=float)
        centers = np.expand_dims(center, axis=0)
        return labels, centers, 1

    try:
        km = KMeans(n_clusters=k_eff, random_state=random_state, n_init="auto")
    except TypeError:
        km = KMeans(n_clusters=k_eff, random_state=random_state, n_init=10)

    try:
        labels = km.fit_predict(X)
        centers = km.cluster_centers_
        return labels, centers, k_eff
    except Exception:
        # Last-resort: single cluster without raising noisy traceback
        labels = np.zeros(n_samples, dtype=int)
        centers = np.zeros((1, n_feats), dtype=float)
        return labels, centers, 1

# ==========================
# Topic term extraction (TF-IDF)
# ==========================
def _top_terms_per_cluster_tfidf(X, labels, vectorizer, top_n: int = MAX_TOP_TERMS) -> Dict[int, List[Tuple[str, float]]]:
    """For TF-IDF input, get highest-weight features per cluster centroid (mean vector)."""
    import numpy as np
    if X is None or getattr(X, "shape", [0])[0] == 0 or vectorizer is None:
        return {}
    n_clusters = int(labels.max()) + 1 if labels.size else 0
    if n_clusters <= 0:
        return {}
    feats = np.array(vectorizer.get_feature_names_out())
    out = {}
    for c in range(n_clusters):
        mask = (labels == c)
        if not np.any(mask):
            out[c] = []
            continue
        centroid = X[mask].mean(axis=0)
        arr = np.asarray(centroid).ravel()
        idx = np.argsort(arr)[::-1][:top_n]
        out[c] = [(feats[i], float(arr[i])) for i in idx if arr[i] > 0]
    return out

# ==========================
# Sidebar (with upload-triggered reset only)
# ==========================
with st.sidebar:
    st.subheader("Input")

    # Upload: when a file is provided, save & hard-reload this page only
    uploaded = st.file_uploader("Upload consolidated CSV", type=["csv"], key="tm_uploader",
                                help="Uploading here will refresh Topic Modelling without affecting other pages.")
    if uploaded is not None:
        try:
            # Save to a timestamped local file to avoid overwriting user's original
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            up_path = Path(f"consolidated_uploaded_{stamp}.csv")
            up_path.write_bytes(uploaded.getvalue())
            # Remember globally so other pages can optionally use it
            st.session_state["consolidated_csv_path"] = str(up_path)
            st.success(f"Uploaded and saved as: {up_path.name}")
            _clear_tm_session("new CSV uploaded")
        except Exception as e:
            st.error(f"Upload failed: {e}")

    # Read from session (set by Normalize/Rating or by an upload above), else default
    input_path = st.text_input(
        "Consolidated CSV path",
        value=st.session_state.get("consolidated_csv_path") or DEFAULT_INPUT,
        help="Changing this text alone will NOT reset the page. Use the uploader above to reload."
    )

    use_embeddings = st.toggle("Use SentenceTransformer embeddings (if available)", value=False,
                               help="If off, uses TF-IDF. If on and model loads, uses dense embeddings.")
    min_words = st.number_input("Chunk min words", 40, 400, 80, step=10,
                                help="We chunk each file so a single document can still produce many samples.")
    max_words = st.number_input("Chunk max words", 80, 600, 180, step=10)

# ==========================
# Load & prepare corpus
# ==========================
st.title("Topic Modelling")
st.caption("Chunk documents → vectorize (TF-IDF or embeddings) → K-Means → topics, words and visuals. Robust to single-file sessions and prevents debug tracebacks.")

df = load_consolidated(input_path)
if df.empty:
    st.warning("No input data. Set **Consolidated CSV path** in the sidebar or upload a CSV.")
    st.stop()

# Build chunks per document
rows: List[Dict[str, Any]] = []
for _, r in df.iterrows():
    doc = str(r.get("doc_name","")) or "(untitled)"
    text = str(r.get("analysis_text",""))
    if not text.strip():
        continue
    chunks = _chunk_text(text, min_words=min_words, max_words=max_words)
    for i, ch in enumerate(chunks):
        rows.append({
            "doc_name": doc,
            "chunk_id": f"{doc}__{i+1}",
            "text": ch,
            "country": str(r.get("country","")),
            "region": str(r.get("unicef_region","")),
            "year": str(r.get("year","")),
        })

corpus = pd.DataFrame(rows)
if corpus.empty:
    st.warning("No chunkable text found. Add content or lower the **Chunk min words**.")
    st.stop()

st.write(f"**Files:** {df['doc_name'].nunique()}  •  **Chunks:** {len(corpus):,}")

# ==========================
# Vectorize
# ==========================
texts = corpus["text"].tolist()

mode = "tfidf"
vec_err = None
X_tfidf, vec, vec_err = vectorize_tfidf(texts)
if use_embeddings:
    X_dense = vectorize_embeddings(texts)
    if X_dense.size != 0:
        X = X_dense
        vec = None
        mode = "emb"
    else:
        X = X_tfidf
        mode = "tfidf"
        if vec_err:
            st.info("Embeddings unavailable; TF-IDF active.")
else:
    X = X_tfidf
    if X is None:
        st.error("Vectorization failed. Please install scikit-learn or switch off embeddings.")
        st.stop()

n_samples = int(getattr(X, "shape", [0])[0] if X is not None else 0)

# ==========================
# K selection & guards
# ==========================
st.markdown("### Clustering")
max_k = max(1, min(20, n_samples))
default_k = min(6, max_k)
k = st.slider("Number of topics (k)", 1, max_k, default_k, step=1)

if n_samples <= 1:
    st.warning("Only one sample available (single small file or strict chunking). Showing a single topic covering 100% of the text.")
    labels = np.zeros(n_samples, dtype=int) if n_samples == 1 else np.array([], dtype=int)
    centers = np.zeros((1, getattr(X, "shape", [0, 0])[1])) if n_samples == 1 else np.empty((0,0))
    k_used = 1
else:
    labels, centers, k_used = cluster_kmeans(X, k)
    if k_used < k:
        st.info(f"Requested **k={k}**, but only **{n_samples}** sample(s) available. Using **k={k_used}**.")

if k_used == 0 or n_samples == 0:
    st.warning("No data to cluster. Please add text or relax filters.")
    st.stop()

corpus["topic"] = labels if labels.size else np.array([0] * len(corpus))

# ==========================
# Topic sizes
# ==========================
sizes = corpus.groupby("topic", as_index=False).size().rename(columns={"size":"count"})
sizes["share"] = sizes["count"] / sizes["count"].sum()

# ==========================
# Top terms (TF-IDF only)
# ==========================
topic_terms: Dict[int, List[Tuple[str, float]]] = {}
if mode == "tfidf" and vec is not None:
    try:
        topic_terms = _top_terms_per_cluster_tfidf(X, corpus["topic"].values, vec, top_n=MAX_TOP_TERMS)
    except Exception:
        topic_terms = {}
        st.info("Could not compute top TF-IDF terms (non-fatal).")

# ==========================
# UI: Summary
# ==========================
left, right = st.columns([2,1])
with left:
    st.markdown("### Topic distribution")
    chart = alt.Chart(sizes).mark_bar().encode(
        x=alt.X("share:Q", axis=alt.Axis(format="~%"), title="Share of chunks"),
        y=alt.Y("topic:N", sort="-x", title="Topic"),
        tooltip=[alt.Tooltip("topic:N"), alt.Tooltip("count:Q"), alt.Tooltip("share:Q", format="~%")]
    ).properties(height=max(240, 28*len(sizes)+40))
    st.altair_chart(chart, use_container_width=True)

with right:
    st.metric("Topics (k used)", int(k_used))
    st.metric("Total chunks", int(len(corpus)))
    file_count = int(df["doc_name"].nunique())
    st.metric("Files", file_count)
    if file_count == 1:
        st.caption("Single file in this session. Chunks still allow per-topic analysis.")

# ==========================
# VISUALS: Scatter (docs & topics) + Terms + Topics per Class + Dendrogram
# ==========================
st.markdown("### Visualizations")

# ---- 2D scatter: UMAP → t-SNE → PCA fallback ----
def _reduce_2d(X):
    n = int(getattr(X, "shape", [0])[0] if X is not None else 0)
    d = int(getattr(X, "shape", [0,0])[1] if X is not None else 0)
    if n == 0 or d == 0:
        return np.empty((0,2))
    # Try UMAP
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=min(15, max(2, n-1)), min_dist=0.1, metric="cosine")
        return reducer.fit_transform(X)
    except Exception:
        # Try TSNE
        try:
            from sklearn.manifold import TSNE
            return TSNE(n_components=2, learning_rate="auto", init="pca", perplexity=min(30, max(2, n//3))).fit_transform(X.toarray() if hasattr(X, "toarray") else X)
        except Exception:
            # PCA
            try:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=2, random_state=42)
                return pca.fit_transform(X.toarray() if hasattr(X, "toarray") else X)
            except Exception:
                return np.empty((0,2))

coords = _reduce_2d(X)
if coords.size:
    pts = pd.DataFrame({
        "x": coords[:,0],
        "y": coords[:,1],
        "topic": corpus["topic"].astype(int),
        "chunk_id": corpus["chunk_id"].astype(str),
        "doc_name": corpus["doc_name"].astype(str)
    })
    st.markdown("**Hierarchical Documents and Topics (2D projection)**")
    sc = alt.Chart(pts).mark_circle(size=60, opacity=0.8).encode(
        x=alt.X("x:Q", axis=None),
        y=alt.Y("y:Q", axis=None),
        color=alt.Color("topic:N", legend=alt.Legend(title="Topic")),
        tooltip=["chunk_id","doc_name","topic"]
    ).properties(height=420)
    st.altair_chart(sc, use_container_width=True)
else:
    st.info("2D projection unavailable (missing UMAP/t-SNE/PCA dependencies).")

# ---- Topic word score bars (per topic) ----
if topic_terms:
    st.markdown("**Topic Word Scores**")
    # Build a single frame with topic, term, weight
    rows_tt = []
    for t, pairs in topic_terms.items():
        for w, val in pairs[:8]:
            rows_tt.append({"topic": int(t), "term": w, "weight": float(val)})
    df_terms = pd.DataFrame(rows_tt)
    if not df_terms.empty:
        # Faceted bars (small multiples)
        ch_terms = alt.Chart(df_terms).mark_bar().encode(
            x=alt.X("weight:Q", title="Score"),
            y=alt.Y("term:N", sort="-x", title=None),
            column=alt.Column("topic:N", title="Topic", header=alt.Header(labelOrient="bottom")),
            tooltip=["term","weight"]
        ).properties(width=160, height=140)
        st.altair_chart(ch_terms, use_container_width=True)
else:
    st.caption("Term bars shown only in TF-IDF mode.")

# ---- Topics per class (doc_name by default; user can switch to country/region/year) ----
st.markdown("**Topics per Class**")
class_field = st.selectbox("Class dimension", ["doc_name","country","region","year"], index=0, key="tm_class_field")
cls = corpus[[class_field, "topic"]].copy()
cls[class_field] = cls[class_field].replace("", "(unknown)")
freq = cls.groupby([class_field, "topic"], as_index=False).size()
if not freq.empty:
    bar_cls = alt.Chart(freq).mark_bar().encode(
        x=alt.X("size:Q", title="Frequency"),
        y=alt.Y(f"{class_field}:N", sort="-x", title="Class"),
        color=alt.Color("topic:N", legend=alt.Legend(title="Topic")),
        tooltip=[class_field, "topic", "size"]
    ).properties(height=max(280, 22*freq[class_field].nunique()))
    st.altair_chart(bar_cls, use_container_width=True)
else:
    st.info("No class frequencies available.")

# ---- Optional: Hierarchical clustering dendrogram (topics) ----
st.markdown("**Hierarchical Clustering (Topics)**")
try:
    # Build a topic × feature representation
    if mode == "tfidf" and vec is not None and topic_terms:
        # Use centroid vectors on the TF-IDF feature space
        n_topics = int(corpus["topic"].max()) + 1
        # Mean per topic (sparse-friendly)
        from scipy.sparse import vstack
        topic_vecs = []
        for t in range(n_topics):
            mask = (corpus["topic"].values == t)
            if hasattr(X, "tocsr"):
                Xi = X[mask]
            else:
                Xi = X[mask, :]
            if Xi.shape[0] == 0:
                topic_vecs.append(np.zeros((1, X.shape[1])))
            else:
                topic_vecs.append(Xi.mean(axis=0))
        # Stack into dense array
        try:
            mat = vstack(topic_vecs).toarray()
        except Exception:
            mat = np.vstack([np.asarray(tv).ravel() for tv in topic_vecs])

    else:
        # Use cluster centers (embeddings) or numeric centers if available
        mat = np.asarray(centers) if centers is not None else np.empty((0,0))

    if mat.size == 0 or mat.shape[0] <= 1:
        st.caption("Dendrogram needs ≥2 topics.")
    else:
        try:
            import scipy.cluster.hierarchy as sch
            import matplotlib.pyplot as plt
            Z = sch.linkage(mat, method="ward")
            fig, ax = plt.subplots(figsize=(8, 4.5))
            sch.dendrogram(Z, labels=[f"Topic {i}" for i in range(mat.shape[0])], leaf_font_size=10, ax=ax)
            ax.set_title("Hierarchical Clustering of Topics")
            plt.tight_layout()
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=160); plt.close(fig)
            st.image(buf.getvalue(), caption="Ward linkage dendrogram", use_column_width=True)
        except Exception:
            st.caption("SciPy/Matplotlib not available for dendrogram.")
except Exception:
    st.caption("Hierarchical clustering skipped (non-fatal).")

# ==========================
# Topic details
# ==========================
st.markdown("### Topic details")
for t in sorted(sizes["topic"].tolist()):
    st.markdown(f"#### Topic {t+1}")
    # term list (if TF-IDF)
    if mode == "tfidf" and topic_terms.get(t):
        terms = ", ".join([w for (w, wgt) in topic_terms[t][:10]])
        st.write(f"Top terms: {terms}")
    elif mode == "emb":
        st.caption("Top terms unavailable in embedding mode (no TF-IDF feature names).")

    # sample snippets
    ex = corpus[corpus["topic"] == t].head(3)
    for _, r in ex.iterrows():
        snip = r["text"]
        snip = (snip[:500] + "…") if len(snip) > 500 else snip
        st.write(f"- `{r['chunk_id']}` — {snip}")

    st.markdown("---")

# ==========================
# Exports
# ==========================
st.markdown("### Export")
out = corpus[["doc_name","chunk_id","topic","text"]].copy()
out["topic"] = out["topic"].astype(int) + 1  # 1-based for humans
fname = f"topics-{_slug(Path(input_path).stem)}-k{k_used}-{dt.datetime.now().strftime('%Y%m%d-%H%M')}.csv"
st.download_button("Download assignments (CSV)", data=out.to_csv(index=False).encode("utf-8"),
                   file_name=fname, mime="text/csv")

st.caption(
    "Notes: Uploading a CSV here refreshes only this page. Navigation between pages does not reset this view. "
    "Guards prevent k > n_samples and single-sample crashes; no cache errors on sparse matrices. "
    "2D projection prefers UMAP (if installed), then t-SNE, then PCA. Dendrogram appears when SciPy is available."
)
