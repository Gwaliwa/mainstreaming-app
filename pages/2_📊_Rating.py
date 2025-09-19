from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Rating • Criteria Assessment", page_icon="⭐", layout="wide")

import os, re, base64, io, zipfile, unicodedata, datetime as dt
from pathlib import Path
import pandas as pd
import numpy as np
import altair as alt
from hashlib import md5
from typing import Dict, Any, List, Tuple

# ─────────────────────────────────────────────────────────────
# Optional semantic imports (graceful fallback if unavailable)
# ─────────────────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None  # fallback to keyword-only

# Optional Word export (fallbacks to .txt if not installed)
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
        except Exception as e:
            st.warning(f"CSS load warning: {e}")
load_css()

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
            <div style="font-weight:800; font-size:1.8rem; line-height:1.1;">Rating</div>
            <div style="font-size:0.95rem; opacity:0.85;">
              0–4 scoring against SG-aligned child-rights dimensions with strengths, gaps, and suggested actions.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )
header()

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

    # Normalize year if possible
    df["year"] = df["year"].astype(str).str.extract(r"(19[5-9]\d|20[0-3]\d)", expand=False)

    # Map org-wide policies/standards/procedures/strategies to Global region (force)
    orgwide_mask = (
        df["doc_type"].astype(str).str.lower().str.contains(
            r"(?:procedure|standard|policy|strategy|safeguard|guidance|brand|information management|communication|comms)",
            regex=True, na=False
        )
        | (df["country"].astype(str).str.strip() == "")
    )
    df.loc[orgwide_mask, "unicef_region"] = "Global"

    return df

# Find the CSV path + cache-bust by mtime
csv_path = st.session_state.get("consolidated_csv_path") or "consolidated.csv"
if not os.path.exists(csv_path):
    st.error("No consolidated data found. Please run **Normalize** first to create `consolidated.csv`.")
    st.stop()

_csv_mtime = os.path.getmtime(csv_path)
df = load_consolidated(csv_path, _csv_mtime)
if df.empty:
    st.warning("Consolidated file is empty. Please reconsolidate in **Normalize**.")
    st.stop()

# =================== DIMENSIONS, CODES, RECS ===================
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
AUDIT_CODES = {
    "Leadership & Accountability": "CM1-LEAD",
    "Policy & Strategy Integration": "CM2-POLICY",
    "Data & Evidence": "CM3-DATA",
    "Participation & Inclusion": "CM4-PARTICIP",
    "Resources & Capacities": "CM5-RESCAP",
    "Partnerships": "CM6-PARTNER",
    "Monitoring, Reporting & Learning": "CM7-MRL",
    "Safeguards / Do No Harm": "CM8-SAFE",
}
DIMENSION_RECS = {
    "Leadership & Accountability": "Appoint a senior child-rights focal point; formalize oversight (quarterly reviews, ToR, decision logs).",
    "Policy & Strategy Integration": "Embed child-rights milestones in corporate/sector strategies; cascade to AWP/logframes.",
    "Data & Evidence": "Define core child-rights indicators; ensure baselines/targets with a lightweight tracker.",
    "Participation & Inclusion": "Institutionalize child/adolescent consultations; document feedback loops and influence on decisions.",
    "Resources & Capacities": "Ring-fence budget lines; deliver targeted training and job aids for mainstreaming practice.",
    "Partnerships": "Clarify roles with government/civil society; co-develop a joint action matrix and escalation channels.",
    "Monitoring, Reporting & Learning": "Add child-rights KPIs to routine reports; schedule reflection notes/after-action reviews.",
    "Safeguards / Do No Harm": "Update risk register and complaints mechanisms; verify mitigation is resourced and monitored.",
}
CRIT_SHORT = {
    "Leadership & Accountability": "LEAD",
    "Policy & Strategy Integration": "POLICY",
    "Data & Evidence": "DATA",
    "Participation & Inclusion": "PARTICIP",
    "Resources & Capacities": "RESCAP",
    "Partnerships": "PARTNER",
    "Monitoring, Reporting & Learning": "MRL",
    "Safeguards / Do No Harm": "SAFE",
}

# ===== Banding schemes & scale options =====
BAND_SCHEMES = {
    "3-level (Gap / Moderate / Strong)": [
        ("Gap",        0.0, 2.0,  "#fca5a5"),
        ("Moderate",   2.0, 3.0,  "#fde68a"),
        ("Strong",     3.0, 4.01, "#86efac"),
    ],
    "4-level (Weak / Satisfactory / Good / Strong)": [
        ("Weak",         0.0, 2.0,  "#fca5a5"),
        ("Satisfactory", 2.0, 3.0,  "#fcd34d"),
        ("Good",         3.0, 3.5,  "#93c5fd"),
        ("Strong",       3.5, 4.01, "#86efac"),
    ],
}
DEFAULT_SCHEME = "3-level (Gap / Moderate / Strong)"

def assign_band(score: float, scheme: str) -> tuple[str, str]:
    for label, lo, hi, color in BAND_SCHEMES[scheme]:
        if lo <= score < hi:
            return label, color
    last = BAND_SCHEMES[scheme][-1]
    return last[0], last[3]

def priority_from_avg(avg: float, scheme: str) -> str:
    if scheme.startswith("3-level"):
        return "High" if avg < 2.0 else ("Medium" if avg < 3.0 else "Low")
    else:
        return "High" if avg < 2.0 else ("Medium" if avg < 3.5 else "Low")

def to_display(score: float, scale: str) -> str:
    return f"{score:.2f}" if scale == "0–4" else f"{round(score/4*100):d}%"

# =================== SEMANTIC MODELS (best-of-both) ===================
@st.cache_resource(show_spinner=False)
def _get_model(name: str):
    if SentenceTransformer is None:
        return None
    return SentenceTransformer(name)

@st.cache_resource(show_spinner=False)
def _load_model_fast():
    if SentenceTransformer is None:
        return (None, None)
    for name in [
        "paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "all-MiniLM-L6-v2",
    ]:
        try:
            m = _get_model(name)
            return (m, name)
        except Exception:
            continue
    return (None, None)

@st.cache_resource(show_spinner=False)
def _load_model_heavy():
    if SentenceTransformer is None:
        return (None, None)
    for name in [
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/paraphrase-mpnet-base-v2",
        "intfloat/e5-base-v2",
    ]:
        try:
            m = _get_model(name)
            return (m, name)
        except Exception:
            continue
    return (None, None)

def _split_sentences(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    sents = re.split(r"(?<=[\.!?])\s+", text.strip())
    return [s.strip() for s in sents if len(s.strip()) >= 20]

def _text_hash(x: str) -> str:
    return md5((x or "").encode("utf-8")).hexdigest()

@st.cache_data(show_spinner=False)
def _embed_sentences_cached(model_name: str, text_hash: str, sentences: Tuple[str, ...]) -> np.ndarray:
    if SentenceTransformer is None or not sentences or not model_name:
        return np.empty((0, 384), dtype=np.float32)
    model = _get_model(model_name)
    emb = model.encode(list(sentences), normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)

def _dim_query(dim: str, kws: List[str]) -> str:
    kw_str = ", ".join(kws[:8])
    return f"{dim}. Child-rights mainstreaming aspects: {kw_str}."

def _dual_stage_semantic(text: str, dim: str, kws: List[str], top_k: int = 6):
    (fast, fast_name) = _load_model_fast()
    (heavy, heavy_name) = _load_model_heavy()
    sents = _split_sentences(text)
    if not sents or fast is None:
        return 0.0, "", {"fast_sim": 0.0, "heavy_sim": 0.0, "conf": "low"}

    q = _dim_query(dim, kws)
    text_h = _text_hash(text)
    sent_arr = tuple(sents)

    # FAST pass
    try:
        qv_fast = fast.encode([q], normalize_embeddings=True).astype(np.float32)[0]
        M_fast = _embed_sentences_cached(fast_name, text_h, sent_arr)
        sims_fast = (M_fast @ qv_fast) if M_fast.size else np.zeros(len(sents), dtype=np.float32)
    except Exception:
        sims_fast = np.zeros(len(sents), dtype=np.float32)

    k = min(top_k, len(sents))
    if k == 0:
        return 0.0, "", {"fast_sim": 0.0, "heavy_sim": 0.0, "conf": "low"}

    top_idx = np.argpartition(sims_fast, -k)[-k:]
    top_idx = top_idx[np.argsort(sims_fast[top_idx])][::-1]
    best_fast_sim = float(sims_fast[top_idx[0]]) if k > 0 else 0.0

    # HEAVY pass
    if heavy is not None:
        try:
            qv_heavy = heavy.encode([q], normalize_embeddings=True).astype(np.float32)[0]
            top_sents = [sents[i] for i in top_idx]
            M_heavy = heavy.encode(top_sents, normalize_embeddings=True)
            sims_heavy = (M_heavy @ qv_heavy)
            best_heavy_idx_local = int(np.argmax(sims_heavy))
            best_heavy_sim = float(sims_heavy[best_heavy_idx_local])
            best_sent = top_sents[best_heavy_idx_local]
            mean_heavy = float(np.mean(sims_heavy))
            lo, hi = 0.30, 0.78
            frac = (mean_heavy - lo) / max(1e-6, (hi - lo))
            frac = float(np.clip(frac, 0.0, 1.0))
            score = round(4.0 * np.sqrt(frac), 2)
        except Exception:
            best_heavy_sim = 0.0
            best_sent = sents[int(top_idx[0])] if k > 0 else ""
            mean_fast = float(np.mean(sims_fast[top_idx])) if k > 0 else 0.0
            lo, hi = 0.30, 0.75
            frac = (mean_fast - lo) / max(1e-6, (hi - lo))
            frac = float(np.clip(frac, 0.0, 1.0))
            score = round(4.0 * np.sqrt(frac), 2)
    else:
        best_heavy_sim = 0.0
        best_sent = sents[int(top_idx[0])] if k > 0 else ""
        mean_fast = float(np.mean(sims_fast[top_idx])) if k > 0 else 0.0
        lo, hi = 0.30, 0.75
        frac = (mean_fast - lo) / max(1e-6, (hi - lo))
        frac = float(np.clip(frac, 0.0, 1.0))
        score = round(4.0 * np.sqrt(frac), 2)

    conf = "high" if score >= 3.2 else ("medium" if score >= 2.2 else "low")
    return float(score), best_sent, {"fast_sim": round(best_fast_sim, 4), "heavy_sim": round(best_heavy_sim, 4), "conf": conf}

def _keyword_signal(text: str, kws: List[str]) -> float:
    if not text:
        return 0.0
    text_l = text.lower()
    hits = 0
    for kw in kws:
        try:
            if re.search(rf"\b{re.escape(kw.lower())}\b", text_l):
                hits += 1
        except re.error:
            if kw.lower() in text_l:
                hits += 1
    ratio = hits / max(1, len(kws))
    return float(np.clip(4.0 * np.sqrt(ratio), 0.0, 4.0))

def _blend_scores(semantic: float, keyword: float) -> float:
    if semantic <= 0.0:
        return round(keyword, 2)
    return round(0.75 * semantic + 0.25 * keyword, 2)

@st.cache_data(show_spinner=False)
def rate_document_cached(text_hash: str, text: str) -> pd.DataFrame:
    rows = []
    scheme = st.session_state.get("band_scheme", "3-level (Gap / Moderate / Strong)")
    for dim, kws in DIMENSIONS.items():
        sem_s, best_sent, _ = _dual_stage_semantic(text, dim, kws, top_k=6)
        kw_s = _keyword_signal(text, kws)
        score = _blend_scores(sem_s, kw_s)
        band, color = assign_band(score, scheme)
        rows.append({
            "dimension": dim,
            "score": float(score),
            "band": band,
            "color": color,
            "evidence": best_sent,
            "audit_code": AUDIT_CODES.get(dim, "-"),
            "recommendation": DIMENSION_RECS.get(dim, ""),
        })
    return pd.DataFrame(rows)

def _overall_summary(df_dim: pd.DataFrame, scheme: str) -> Dict[str, Any]:
    overall = float(df_dim["score"].mean()) if not df_dim.empty else 0.0
    return {"overall": round(overall, 2), "priority": priority_from_avg(overall, scheme)}

# =================== HELPERS: naming, streams, evidence, docx ===================
def _slug(s: str, maxlen: int = 64) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s[:maxlen] or "file"

def infer_stream_from_row(row: dict) -> str:
    t = f"{row.get('doc_type','')} {row.get('doc_name','')}".lower()
    if re.search(r"(procedure|standard|policy|strategy|safeguard|guidance|branding|information management|communication|comms)", t):
        return "Communication"
    if re.search(r"(country programme|cpd\b)", t):
        return "CountryProgramme"
    return "Other"

def infer_stream_from_frame(df_like) -> str:
    try:
        for _, r in df_like.iterrows():
            s = f"{r.get('doc_name','')} {r.get('doc_type','')}".lower()
            if re.search(r"(country programme|cpd\b)", s): return "CountryProgramme"
            if re.search(r"(procedure|standard|policy|strategy|safeguard|guidance|branding|information management|communication|comms)", s): return "Communication"
    except Exception:
        pass
    return "Communication"

def build_filename(stream: str, view: str, focus: str, region: str, year: str, band_scheme: str, ext: str) -> str:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M")
    band = "3band" if "3-level" in (band_scheme or "") else "4band"
    return f"{_slug(stream)}-{_slug(view)}-{_slug(focus)}-{_slug(region or 'All')}-{_slug(year or 'All')}-{band}-{ts}.{ext}"

def evidence_paragraph_by_document(dim_df: pd.DataFrame) -> str:
    lines = []
    for _, r in dim_df.sort_values("dimension").iterrows():
        ev = str(r.get("evidence","")).strip()
        if not ev: continue
        lines.append(f"- {r['dimension']}: {ev.rstrip('.')}.")
    return "\n".join(lines) or "- No explicit evidence sentences were detected."

def evidence_paragraph_by_criteria(crit_df: pd.DataFrame) -> str:
    lines = []
    for _, r in crit_df.sort_values("score", ascending=False).iterrows():
        ev = str(r.get("evidence","")).strip()
        if not ev: continue
        lines.append(f"- {r['doc_name']}: {ev.rstrip('.')}.")
    return "\n".join(lines) or "- No explicit evidence sentences were detected."

def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

def make_docx_bytes(title: str, subtitle: str, table_df: pd.DataFrame, paragraph_text: str) -> tuple[str, bytes]:
    if not DOCX_OK:
        txt = f"{title}\n{subtitle}\n\nEvidence (narrative)\n{paragraph_text}\n\nDetails\n{table_df.to_csv(index=False)}"
        return "text/plain", txt.encode("utf-8")
    doc = Document()
    styles = doc.styles["Normal"].font
    styles.name = "Calibri"; styles.size = Pt(11)
    doc.add_heading(title, 0)
    doc.add_paragraph(subtitle)
    doc.add_heading("Evidence (narrative)", level=1)
    for line in paragraph_text.splitlines():
        if line.strip():
            doc.add_paragraph(line)
    doc.add_heading("Details", level=1)
    cols = list(table_df.columns)
    t = doc.add_table(rows=1, cols=len(cols))
    hdr = t.rows[0].cells
    for i, c in enumerate(cols): hdr[i].text = str(c)
    for _, r in table_df.iterrows():
        cells = t.add_row().cells
        for i, c in enumerate(cols):
            cells[i].text = str(r[c])
    bio = io.BytesIO()
    doc.save(bio)
    return "application/vnd.openxmlformats-officedocument.wordprocessingml.document", bio.getvalue()

# =================== SIDEBAR / FILTERS ===================
with st.sidebar:
    st.subheader("Filters")
    regions = ["All"] + sorted([x for x in df["unicef_region"].fillna("").unique().tolist() if x])
    years = ["All"] + sorted([x for x in df["year"].fillna("").unique().tolist() if x])
    region_f = st.selectbox("Region", regions, index=0, key="rating_region")
    year_f = st.selectbox("Year", years, index=0, key="rating_year")
    st.caption("Global/org-wide policies are included for every region view; the Region filter adds any regional docs on top of Global.")

    st.markdown("---")
    st.subheader("Scoring display")
    band_scheme = st.radio("Banding", list(BAND_SCHEMES.keys()), index=list(BAND_SCHEMES.keys()).index(DEFAULT_SCHEME), horizontal=False, key="band_scheme")
    scale_mode = st.radio("Score scale", ["0–4", "0–100%"], index=0, horizontal=True, key="scale_mode")

def _apply_filters(df_in: pd.DataFrame, region: str, year: str) -> pd.DataFrame:
    out = df_in.copy()
    if region != "All":
        reg = out["unicef_region"].astype(str)
        out = out[(reg == region) | (reg == "Global")]
    if year != "All":
        out = out[out["year"].astype(str) == year]
    return out

fdf = _apply_filters(df, st.session_state.get("rating_region", "All"), st.session_state.get("rating_year", "All"))
if fdf.empty:
    st.info("No documents match the current filters.")
    st.stop()

# =================== VIEW TOGGLE ===================
view_mode = st.radio("View", ["By criteria", "By document"], horizontal=True, index=0)

# =================== BY CRITERIA ===================
if view_mode == "By criteria":
    criteria_all = list(DIMENSIONS.keys())
    sel_criteria = st.selectbox("Criteria", criteria_all, index=0)

    # Per-document scores for selected criteria
    per_doc_rows: List[Dict[str, Any]] = []
    with st.spinner("Scoring documents for selected criteria…"):
        for _, row in fdf.iterrows():
            text = str(row.get("analysis_text", ""))
            if not text:
                continue
            th = _text_hash(text)
            dim_df = rate_document_cached(th, text)
            one = dim_df[dim_df["dimension"] == sel_criteria].iloc[0]
            per_doc_rows.append({
                "doc_name": str(row.get("doc_name", "")),
                "doc_type": str(row.get("doc_type", "")),
                "country": str(row.get("country", "")),
                "unicef_region": str(row.get("unicef_region", "")),
                "year": str(row.get("year", "")),
                "score": float(one["score"]),
                "band": str(one["band"]),
                "color": str(one["color"]),
                "evidence": str(one["evidence"]),
                "audit_code": str(one["audit_code"]),
                "recommendation": str(one["recommendation"]),
            })
    crit_df = pd.DataFrame(per_doc_rows).sort_values("score", ascending=False)
    avg_score = float(crit_df["score"].mean()) if not crit_df.empty else 0.0
    priority = priority_from_avg(avg_score, st.session_state["band_scheme"])

    l, r = st.columns([2,1])
    with l:
        st.markdown(f"### {sel_criteria}")
        st.write(f"**Audit code:** {AUDIT_CODES.get(sel_criteria,'-')}  |  **Suggested action:** {DIMENSION_RECS.get(sel_criteria,'')}")
    with r:
        st.metric("Average score", to_display(avg_score, st.session_state["scale_mode"]))
        st.write(f"**Priority:** {priority}")

    # Per-doc bar chart
    chart_data = crit_df[["doc_name","score","band","color"]].copy()
    chart = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Score (0–4)"),
        y=alt.Y('doc_name:N', sort='-x', title='Document'),
        color=alt.Color('band:N', scale=alt.Scale(
            domain=[b[0] for b in BAND_SCHEMES[st.session_state["band_scheme"]]],
            range=[b[3] for b in BAND_SCHEMES[st.session_state["band_scheme"]]]
        )),
        tooltip=['doc_name','band','score']
    ).properties(height=min(500, 22*len(chart_data)+60))
    st.altair_chart(chart, use_container_width=True)

    # Detailed table + download (with formatted score for display)
    show = crit_df.copy()
    show["score_display"] = show["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
    show_cols = ["doc_name","country","unicef_region","year","score","score_display","band","evidence","recommendation","audit_code"]
    st.markdown("#### Documents (evidence & recommendation)")
    st.dataframe(show[show_cols], use_container_width=True, hide_index=True)

    # ==== EXPORTS: BY CRITERIA ====
    band_scheme = st.session_state.get("band_scheme", DEFAULT_SCHEME)
    stream = infer_stream_from_frame(crit_df)
    focus  = CRIT_SHORT.get(sel_criteria, sel_criteria)
    region = st.session_state.get("rating_region", "All")
    year   = st.session_state.get("rating_year", "All")

    crit_csv_df = show[["doc_name","country","unicef_region","year","score","band","evidence","recommendation","audit_code"]].copy()
    crit_csv_df.insert(0, "criteria", sel_criteria)
    crit_csv_df.insert(1, "average", round(avg_score, 2))
    crit_csv_df.insert(2, "priority", priority)

    para_crit = evidence_paragraph_by_criteria(show)

    csv_name  = build_filename(stream, "by-criteria", focus, region, year, band_scheme, "csv")
    docx_name = build_filename(stream, "by-criteria", focus, region, year, band_scheme, "docx" if DOCX_OK else "txt")
    zip_name  = build_filename(stream, "by-criteria", focus, region, year, band_scheme, "zip")

    st.download_button("Download CSV (this criteria)",
        data=df_to_csv_bytes(crit_csv_df), file_name=csv_name, mime="text/csv")

    title = f"{stream} — By criteria"
    subtitle = f"Criteria: {sel_criteria} | Region: {region} | Year: {year} | Average: {avg_score:.2f} | Priority: {priority}"
    mime, doc_bytes = make_docx_bytes(title, subtitle, crit_csv_df, para_crit)
    st.download_button("Download Word (with evidence)", data=doc_bytes, file_name=docx_name, mime=mime)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(csv_name, crit_csv_df.to_csv(index=False))
        z.writestr(docx_name, doc_bytes)
    st.download_button("Download ZIP (CSV + Word)", data=zip_buf.getvalue(), file_name=zip_name, mime="application/zip")

    # ===== Overall across ALL criteria (current filters) =====
    st.markdown("### Overall across all criteria (current filters)")
    agg_frames = []
    with st.spinner("Aggregating all criteria across documents…"):
        for _, row in fdf.iterrows():
            text = str(row.get("analysis_text", ""))
            if not text:
                continue
            th = _text_hash(text)
            ddf = rate_document_cached(th, text)
            agg_frames.append(ddf)
    if agg_frames:
        all_dim = pd.concat(agg_frames, ignore_index=True)
        grouped = all_dim.groupby("dimension", as_index=False).agg(score=("score","mean"))
        grouped["band"] = grouped["score"].apply(lambda x: assign_band(x, st.session_state["band_scheme"])[0])
        grouped["color"] = grouped["score"].apply(lambda x: assign_band(x, st.session_state["band_scheme"])[1])

        c = alt.Chart(grouped).mark_bar().encode(
            x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Score (0–4)"),
            y=alt.Y('dimension:N', sort='-x'),
            color=alt.Color('band:N', scale=alt.Scale(
                domain=[b[0] for b in BAND_SCHEMES[st.session_state["band_scheme"]]],
                range=[b[3] for b in BAND_SCHEMES[st.session_state["band_scheme"]]]
            )),
            tooltip=['dimension','band','score']
        ).properties(height=300)
        st.altair_chart(c, use_container_width=True)

        s1, s2 = st.columns(2)
        with s1:
            strengths = grouped[grouped["band"] == "Strong"]
            title_s = "**Top strengths**" if not strengths.empty else "**Highest scoring (no Strong yet)**"
            st.markdown(title_s)
            ts = (strengths if not strengths.empty else grouped.sort_values("score", ascending=False).head(3))[["dimension","score"]].copy()
            ts["score"] = ts["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
            st.table(ts)
        with s2:
            gaps_label = "Gap" if st.session_state["band_scheme"].startswith("3-level") else "Weak"
            gaps = grouped[grouped["band"] == gaps_label]
            title_g = "**Top gaps**" if not gaps.empty else "**Lowest scoring (no Gap/Weak)**"
            st.markdown(title_g)
            tg = (gaps if not gaps.empty else grouped.sort_values("score").head(3))[["dimension","score"]].copy()
            tg["score"] = tg["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
            st.table(tg)

        rec_df = grouped.copy()
        rec_df["priority"] = rec_df["score"].apply(lambda s: priority_from_avg(s, st.session_state["band_scheme"]))
        rec_df["score_display"] = rec_df["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
        rec_df["recommendation"] = rec_df["dimension"].apply(lambda d: DIMENSION_RECS.get(d, ""))
        rec_df["audit_code"] = rec_df["dimension"].apply(lambda d: AUDIT_CODES.get(d, "-"))
        st.markdown("#### Recommended focus actions")
        st.dataframe(rec_df[["dimension","score_display","band","priority","recommendation","audit_code"]],
                     use_container_width=True, hide_index=True)

# =================== BY DOCUMENT ===================
else:
    # Document picker
    doc_names = fdf["doc_name"].fillna("").astype(str).tolist()
    prev_doc = st.session_state.get("selected_doc_name")
    sel_index = doc_names.index(prev_doc) if prev_doc in doc_names else 0
    sel_doc = st.selectbox("Document", doc_names, index=sel_index)
    st.session_state["selected_doc_name"] = sel_doc

    active_row = fdf[fdf["doc_name"].astype(str) == sel_doc].head(1)
    if active_row.empty:
        st.error("Selected doc not found in filtered set.")
        st.stop()

    meta = active_row.iloc[0].to_dict()
    text = str(meta.get("analysis_text", ""))
    th = _text_hash(text)

    with st.spinner("Scoring dimensions…"):
        dim_df = rate_document_cached(th, text)
        dim_df["band"] = dim_df["score"].apply(lambda s: assign_band(s, st.session_state["band_scheme"])[0])
        dim_df["color"] = dim_df["score"].apply(lambda s: assign_band(s, st.session_state["band_scheme"])[1])
        summary = _overall_summary(dim_df, st.session_state["band_scheme"])

    left, right = st.columns([2,1])
    with left:
        st.markdown(f"**Document:** {meta.get('doc_name','')}")
        st.markdown(
            f"**Type:** {meta.get('doc_type','')}  |  **Country:** {meta.get('country','')}  |  **Region:** {meta.get('unicef_region','')}  |  **Year:** {meta.get('year','')}"
        )
    with right:
        st.metric("Overall score", to_display(summary["overall"], st.session_state["scale_mode"]))
        st.caption(f"Priority from overall: {summary['priority']}")

    st.markdown("### Dimension ratings")
    show = dim_df.copy()
    show["score_display"] = show["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
    show_cols = ["audit_code","dimension","score","score_display","band","evidence","recommendation"]
    st.dataframe(show[show_cols], use_container_width=True, hide_index=True)

    chart = alt.Chart(dim_df).mark_bar().encode(
        x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Score (0–4)"),
        y=alt.Y('dimension:N', sort='-x'),
        color=alt.Color('band:N', scale=alt.Scale(
            domain=[b[0] for b in BAND_SCHEMES[st.session_state["band_scheme"]]],
            range=[b[3] for b in BAND_SCHEMES[st.session_state["band_scheme"]]]
        )),
        tooltip=['dimension','band','score']
    ).properties(height=280)
    st.altair_chart(chart, use_container_width=True)

    # ==== EXPORTS: BY DOCUMENT ====
    stream = infer_stream_from_row(meta)
    focus  = meta.get("doc_name", "document")
    region = meta.get("unicef_region", "All") or "All"
    year   = meta.get("year", "All") or "All"
    band_scheme = st.session_state.get("band_scheme", DEFAULT_SCHEME)

    doc_csv_df = dim_df[["audit_code","dimension","score","band","evidence","recommendation"]].copy()
    doc_csv_df.insert(0, "doc_name", focus)
    doc_csv_df.insert(1, "overall", round(summary["overall"], 2))
    doc_csv_df.insert(2, "priority", summary.get("priority", ""))

    para_doc = evidence_paragraph_by_document(dim_df)

    csv_name  = build_filename(stream, "by-document", focus, region, year, band_scheme, "csv")
    docx_name = build_filename(stream, "by-document", focus, region, year, band_scheme, "docx" if DOCX_OK else "txt")
    zip_name  = build_filename(stream, "by-document", focus, region, year, band_scheme, "zip")

    st.download_button("Download CSV (this document)",
        data=df_to_csv_bytes(doc_csv_df), file_name=csv_name, mime="text/csv")

    title = f"{stream} — By document"
    subtitle = f"Document: {focus} | Region: {region} | Year: {year} | Overall: {summary['overall']:.2f} | Priority: {summary.get('priority','')}"
    mime, doc_bytes = make_docx_bytes(title, subtitle, doc_csv_df, para_doc)
    st.download_button("Download Word (with evidence)", data=doc_bytes, file_name=docx_name, mime=mime)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(csv_name, doc_csv_df.to_csv(index=False))
        z.writestr(docx_name, doc_bytes)
    st.download_button("Download ZIP (CSV + Word)", data=zip_buf.getvalue(), file_name=zip_name, mime="application/zip")

# =================== FOOTNOTE ===================
st.caption(
    "Priority is derived from your chosen band thresholds. "
    "Semantic (MiniLM→MPNet/E5) runs when 'sentence-transformers' + 'torch' are installed; otherwise it falls back to keywords."
)
