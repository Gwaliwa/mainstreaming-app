# pages/1_📋_Summary.py
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Summary • Roll-ups & Strengths/Gaps", page_icon="📋", layout="wide")

import os, re, base64, math
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import altair as alt

# Optional semantic deps (graceful fallback)
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

# ======= STYLE / HEADER =======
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
            <div style="font-weight:800; font-size:1.8rem; line-height:1.1;">Summary</div>
            <div style="font-size:0.95rem; opacity:0.85;">
              Roll-ups across documents: overall score, strengths, gaps, and coverage by criterion.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

load_css(); header()

# ======= CONSTANTS =======
DIMENSIONS: Dict[str, List[str]] = {
    "Leadership & Accountability": ["leadership","accountability","responsibility","mandate","governance","oversight","coordination","focal point"],
    "Policy & Strategy Integration": ["mainstream","integration","policy","strategy","planning","framework","guidance","standards","normative"],
    "Data & Evidence": ["data","evidence","indicators","baseline","monitoring","evaluation","M&E","assessment","research","survey"],
    "Participation & Inclusion": ["participation","consultation","engagement","inclusion","stakeholder","rights holder","adolescent","children"],
    "Resources & Capacities": ["budget","resources","financing","human resources","capacity","training","skills","tools","systems"],
    "Partnerships": ["partners","partnerships","civil society","government","private sector","UN","interagency","coordination"],
    "Monitoring, Reporting & Learning": ["monitoring","reporting","learning","lessons","results framework","logframe","performance","KPIs","dashboard"],
    "Safeguards / Do No Harm": ["safeguard","risk","mitigation","protection","do no harm","safety","complaint","grievance","incident"],
}

BAND_SCHEMES = {
    "4-band (Weak/Satisfactory/Good/Strong)": {"weak": 0.0, "satisfactory": 2.0, "good": 3.0, "strong": 3.5},
    "3-band (Gap/Moderate/Strong)": {"gap": 0.0, "moderate": 2.5, "strong": 3.2},
}

# ======= LOAD DATA =======
@st.cache_data(show_spinner=False)
def load_consolidated(path: str, _key: float) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Ensure expected metadata columns exist
    for col in ["doc_name","doc_type","country","unicef_region","year"]:
        if col not in df.columns:
            df[col] = ""

    # Ensure analysis_text exists
    if "analysis_text" not in df.columns:
        for cand in ["Findings","section_text","full_text"]:
            if cand in df.columns:
                df["analysis_text"] = df[cand].fillna("")
                break
        else:
            df["analysis_text"] = ""

    # Normalize year if possible
    df["year"] = df["year"].astype(str).str.extract(r"(19[5-9]\d|20[0-3]\d)", expand=False)

    # Force org-wide policies/standards/procedures/strategies to Global region
    orgwide_mask = (
        df["doc_type"].astype(str).str.lower().str.contains(
            r"(?:procedure|standard|policy|strategy|safeguard|guidance|brand|information management|communication|comms)",
            regex=True, na=False
        ) | (df["country"].astype(str).str.strip() == "")
    )
    df.loc[orgwide_mask, "unicef_region"] = "Global"

    df["analysis_text"] = df["analysis_text"].fillna("").astype(str)
    return df

csv_path = st.session_state.get("consolidated_csv_path") or "consolidated.csv"
if not os.path.exists(csv_path):
    st.error("No consolidated data found. Please run **Normalize** first to create `consolidated.csv`.")
    st.stop()

_csv_mtime = os.path.getmtime(csv_path)
df_all = load_consolidated(csv_path, _csv_mtime)

# ======= SIDEBAR FILTERS =======
with st.sidebar:
    st.subheader("Filters")
    regions = ["All"] + sorted([x for x in df_all["unicef_region"].fillna("").unique().tolist() if x])
    years   = ["All"] + sorted([x for x in df_all["year"].fillna("").unique().tolist() if x])
    dtypes  = ["All"] + sorted([x for x in df_all["doc_type"].fillna("").unique().tolist() if x])

    region_f = st.selectbox("Region", regions, index=0)
    year_f   = st.selectbox("Year", years, index=0)
    dtype_f  = st.selectbox("Doc type", dtypes, index=0)

    scheme_name = st.selectbox("Band scheme", list(BAND_SCHEMES.keys()), index=0)

    st.subheader("Scoring mode")
    use_semantic = st.checkbox("Use semantic signal (if Sentence-Transformers installed)", value=True)
    sim_weight   = st.slider("Semantic weight", 0.0, 1.0, 0.75, 0.05)
    top_k        = st.slider("Top-k sentences per criterion", 2, 10, 6, 1)
    sim_lo       = st.slider("Similarity low (calibration)", 0.20, 0.50, 0.30, 0.01)
    sim_hi       = st.slider("Similarity high (calibration)", 0.60, 0.95, 0.78, 0.01)

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if region_f != "All":
        out = out[out["unicef_region"].astype(str).eq(region_f) | out["unicef_region"].astype(str).eq("Global")]
    if year_f != "All":
        out = out[out["year"].astype(str).eq(year_f)]
    if dtype_f != "All":
        out = out[out["doc_type"].astype(str).str.contains(re.escape(dtype_f), case=False, na=False)]
    return out

df_f = apply_filters(df_all)
df_f["analysis_len"] = df_f["analysis_text"].str.len()
df_an = df_f[df_f["analysis_len"] > 50].copy()

# ======= WHY EMPTY? (diagnostics) =======
diag_cols = st.columns(4)
diag_cols[0].metric("Loaded docs", f"{len(df_all):,}")
diag_cols[1].metric("After filters", f"{len(df_f):,}")
diag_cols[2].metric("Analyzable (len>50)", f"{len(df_an):,}")
diag_cols[3].metric("No-text rows dropped", f"{len(df_f) - len(df_an):,}")

if df_an.empty:
    st.warning(
        "No analyzable documents in the current view. Try **Reset filters**, upload more files in **Normalize**, "
        "or ensure your CSV has an `analysis_text` column with content."
    )
    st.stop()

# ======= SIMPLE UTILITIES =======
def split_sentences(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    # stitch common abbreviations
    merged = []
    for chunk in parts:
        if not merged:
            merged.append(chunk); continue
        prev = merged[-1]
        if re.search(r'(?:\b[A-Za-z]\.){2,}$', prev) or re.search(r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Fig|Eq|No|pp|vs|Inc|Ltd|Co|Dept|Ref|Art|Annex|et al)\.$', prev):
            merged[-1] = prev + ' ' + chunk
        else:
            merged.append(chunk)
    return [s.strip() for s in merged if len(s.strip()) >= 20]

@st.cache_resource(show_spinner=False)
def load_st_model():
    if SentenceTransformer is None:
        return None
    for name in [
        "sentence-transformers/all-mpnet-base-v2",
        "paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "all-MiniLM-L6-v2",
    ]:
        try:
            return SentenceTransformer(name)
        except Exception:
            continue
    return None

def semantic_score(text: str, dim: str, kws: List[str], k: int, lo: float, hi: float) -> Tuple[float, str]:
    """Return (0–4 score, best evidence sentence)."""
    sents = split_sentences(text)
    if not sents:
        return 0.0, ""
    model = load_st_model()
    if (not model) or (not use_semantic):
        return 0.0, ""
    try:
        q = f"{dim}. Child-rights mainstreaming: {', '.join(kws[:8])}."
        S = model.encode(sents, normalize_embeddings=True)
        qv = model.encode([q], normalize_embeddings=True)[0]
        sims = (S @ qv)  # cosine
        top = np.argsort(sims)[::-1][:max(1,k)]
        mean_sim = float(np.mean(sims[top]))
        frac = max(0.0, min(1.0, (mean_sim - lo) / max(1e-6, (hi - lo))))
        score = round(4.0 * math.sqrt(frac), 3)
        best_sent = sents[int(top[0])]
        return score, best_sent
    except Exception:
        return 0.0, sents[0]

def keyword_score(text: str, kws: List[str]) -> Tuple[float, int]:
    """Return (0–4 score, total hits). Uses ratio of unique keyword hits."""
    T = text.lower()
    unique = 0
    total_hits = 0
    for kw in kws:
        pat = rf"\b{re.escape(kw.lower())}\b"
        hits = len(re.findall(pat, T))
        total_hits += hits
        if hits > 0:
            unique += 1
    # ratio of unique keywords (cap at 1.0), map with sqrt for smoother mid-range
    denom = max(1, min(8, len(kws)))
    ratio = min(1.0, unique / denom)
    score = round(4.0 * math.sqrt(ratio), 3)
    return score, total_hits

def blend_scores(sem: float, kw: float, weight_sem: float) -> float:
    return round(weight_sem * sem + (1.0 - weight_sem) * kw, 3)

def band_name(score: float, scheme: Dict[str, float]) -> str:
    if "weak" in scheme:  # 4-band
        if score >= scheme["strong"]: return "Strong"
        if score >= scheme["good"]: return "Good"
        if score >= scheme["satisfactory"]: return "Satisfactory"
        return "Weak"
    else:  # 3-band
        if score >= scheme["strong"]: return "Strong"
        if score >= scheme["moderate"]: return "Moderate"
        return "Gap"

# ======= SCORE ALL DOCS =======
rows = []
for _, r in df_an.iterrows():
    text = str(r["analysis_text"])
    per_dim_scores = {}
    per_dim_kw_hits = {}
    per_dim_best = {}
    for dim, kws in DIMENSIONS.items():
        sem_s, best = semantic_score(text, dim, kws, top_k, sim_lo, sim_hi)
        kw_s, kw_hits = keyword_score(text, kws)
        final = blend_scores(sem_s, kw_s, sim_weight if SentenceTransformer is not None and use_semantic else 0.0)
        per_dim_scores[dim] = final
        per_dim_kw_hits[dim] = kw_hits
        per_dim_best[dim] = best
    overall = round(float(np.mean(list(per_dim_scores.values()))), 3)
    rows.append({
        "doc_name": r.get("doc_name",""), "doc_type": r.get("doc_type",""),
        "country": r.get("country",""), "unicef_region": r.get("unicef_region",""),
        "year": r.get("year",""), "overall": overall, **{f"{k}": v for k,v in per_dim_scores.items()}
    })

scores_df = pd.DataFrame(rows)

scheme = BAND_SCHEMES[scheme_name]
scores_df["priority"] = pd.cut(
    scores_df["overall"],
    bins=[-1, scheme.get("moderate", scheme.get("satisfactory", 2.0)), scheme.get("strong", 3.2), 5],
    labels=["High", "Medium", "Low"]
)

# ======= KPI STRIP =======
c1, c2, c3 = st.columns(3)
c1.metric("Documents summarized", f"{len(scores_df):,}")
c2.metric("Mean overall score", f"{scores_df['overall'].mean():.2f}")
c3.metric("Strong band threshold", f"{scheme.get('strong', 3.2):.2f}")

# ======= TABLE: OVERALL BY DOCUMENT =======
st.markdown("### Overall by Document")
show_cols = ["doc_name","doc_type","country","unicef_region","year","overall","priority"]
st.dataframe(scores_df[show_cols].sort_values("overall", ascending=False),
             use_container_width=True, hide_index=True)

# ======= CHART: AVERAGE BY CRITERION =======
avg_by_dim = pd.DataFrame({
    "dimension": list(DIMENSIONS.keys()),
    "avg_score": [scores_df[d].mean() for d in DIMENSIONS.keys()]
}).sort_values("avg_score", ascending=False)

st.markdown("### Average Score by Criterion")
chart = alt.Chart(avg_by_dim).mark_bar().encode(
    x=alt.X("avg_score:Q", title="Average (0–4)"),
    y=alt.Y("dimension:N", sort="-x", title="Criterion"),
    tooltip=["dimension","avg_score"]
).properties(height=320)
st.altair_chart(chart, use_container_width=True)

# ======= TOP STRENGTHS / GAPS =======
strong_cut = scheme.get("strong", 3.2)
gap_cut = scheme.get("moderate", scheme.get("satisfactory", 2.0))

dim_means = avg_by_dim.copy()
top_strengths = dim_means[dim_means["avg_score"] >= strong_cut].head(5)
top_gaps = dim_means[dim_means["avg_score"] < gap_cut].tail(5).sort_values("avg_score")

st.markdown("### Top strengths")
if top_strengths.empty:
    st.info("No dimensions in the Strong band; showing highest scoring instead.")
    st.dataframe(dim_means.head(5), use_container_width=True, hide_index=True)
else:
    st.dataframe(top_strengths, use_container_width=True, hide_index=True)

st.markdown("### Top gaps")
if top_gaps.empty:
    st.info("No dimensions below the Gap/Moderate cutoff; showing lowest scoring instead.")
    st.dataframe(dim_means.tail(5).sort_values("avg_score"), use_container_width=True, hide_index=True)
else:
    st.dataframe(top_gaps, use_container_width=True, hide_index=True)

# ======= BY DOC TYPE (COUNT) =======
st.markdown("### Documents by Type")
by_type = df_an.groupby("doc_type", dropna=False).size().reset_index(name="docs").sort_values("docs", ascending=False)
bar2 = alt.Chart(by_type).mark_bar().encode(
    x=alt.X("docs:Q", title="Documents"),
    y=alt.Y("doc_type:N", sort="-x", title="Type"),
    tooltip=["doc_type","docs"]
).properties(height=min(320, 24*len(by_type)+60))
st.altair_chart(bar2, use_container_width=True)

# ======= DOWNLOADS =======
st.markdown("#### Downloads")
st.download_button(
    "Download CSV (document scores)",
    data=scores_df.to_csv(index=False).encode("utf-8"),
    file_name="Summary_DocumentScores.csv",
    mime="text/csv"
)
avg_out = avg_by_dim.copy()
avg_out["band"] = avg_out["avg_score"].apply(lambda x: band_name(x, scheme))
st.download_button(
    "Download CSV (average by criterion)",
    data=avg_out.to_csv(index=False).encode("utf-8"),
    file_name="Summary_AverageByCriterion.csv",
    mime="text/csv"
)

# ======= NOTES =======
st.caption(
    "Notes: Scores default to **keyword-based quick signals**; if a Sentence-Transformers model is installed and "
    "the toggle is on, a semantic similarity signal is blended in. "
    "Org-wide policies are mapped to **Global** so region filters don’t hide them. "
    "If the page ever looks empty, check the diagnostics row above and reset filters."
)
