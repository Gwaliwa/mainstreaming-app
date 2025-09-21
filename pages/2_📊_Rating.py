# pages/2_⭐_Rating.py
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

# Optional mapping libs (graceful fallback)
try:
    import plotly.express as px
except Exception:
    px = None

try:
    import pydeck as pdk
except Exception:
    pdk = None

# =================== ENV FLAGS (robust) ===================
def _env_true(name: str, default: str = "0") -> bool:
    return (os.getenv(name, default) or "").strip().lower() in {"1","true","yes","on"}

USE_HEAVY     = _env_true("MAINSTREAMING_HEAVY", "0")  # enable heavy encoder path
REQUIRE_HEAVY = _env_true("REQUIRE_HEAVY", "0")        # hard-fail if heavy not available

# ---- Semantic/keyword behavior knobs ----
SEM_TOP_K = int(os.getenv("SEM_TOP_K", "8"))                 # how many top sentences to average (fast path)
KEYWORD_WEIGHT = float(os.getenv("KEYWORD_WEIGHT", "0.25"))  # 0=semantic-only, 0.25=current blend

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

    # Respect regions exactly as exported by Normalize (only trim)
    df["unicef_region"] = df["unicef_region"].astype(str).str.strip()
    df["country"]       = df["country"].astype(str).str.strip()
    df["doc_type"]      = df["doc_type"].astype(str).str.strip()

    # Normalize year if possible
    df["year"] = df["year"].astype(str).str.extract(r"(19[5-9]\d|20[0-3]\d)", expand=False)

    return df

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

# --- SMART, EVIDENCE-DRIVEN ACTIONS (replaces curated text at runtime) ---
DEFAULT_DIMENSION_RECS = DIMENSION_RECS  # keep originals as fallback

def _kw_coverage(text: str, kws: list[str]) -> tuple[float, list[str]]:
    tl = (text or "").lower()
    hits, missing = 0, []
    for kw in kws:
        if re.search(rf"\b{re.escape(kw.lower())}\b", tl):
            hits += 1
        else:
            missing.append(kw)
    cov = hits / max(1, len(kws))
    return float(cov), missing

_DIM_ACTION_HINTS = {
    "Leadership & Accountability": ("assign ownership", "oversight cadence", "decision log / ToR"),
    "Policy & Strategy Integration": ("embed milestones", "update strategy/plan", "cascade to logframe"),
    "Data & Evidence": ("define indicators", "baseline & targets", "tracker/dashboard"),
    "Participation & Inclusion": ("consult adolescents/children", "feedback loop", "document influence"),
    "Resources & Capacities": ("budget line", "training/jobaids", "role clarity"),
    "Partnerships": ("roles/MoU", "joint action matrix", "escalation channel"),
    "Monitoring, Reporting & Learning": ("add KPIs", "after-action reviews", "learning notes"),
    "Safeguards / Do No Harm": ("risk register", "mitigation resourcing", "complaints/CFM checks"),
}

def _pick_missing(missing: list[str], n: int = 3) -> list[str]:
    # prefer multiword, then longest — keeps suggestions focused
    missing_sorted = sorted(missing, key=lambda x: (-int(" " in x), -len(x)))
    return missing_sorted[:n]

def generate_smart_action(dim: str, score: float, evidence: str, kws: list[str]) -> str:
    cov, missing = _kw_coverage(evidence, kws)
    missing_3 = _pick_missing(missing, 3)
    hints = _DIM_ACTION_HINTS.get(dim, ("assign owner", "add KPIs", "document evidence"))

    # Tone by score band
    if score < 2.0:
        lead = "Immediate gap fix:"
        thrust = (
            f" establish {hints[0]} and a clear {hints[1]}; "
            f"include {hints[2]} this quarter."
        )
    elif score < 3.0:
        lead = "Strengthen practice:"
        thrust = (
            f" formalize {hints[0]} and track progress via {hints[2]}; "
            f"update plans to reflect {hints[1]}."
        )
    else:
        lead = "Sustain & scale:"
        thrust = (
            f" keep {hints[0]} visible; "
            f"integrate {hints[1]} into routine reviews and publish {hints[2]} summaries."
        )

    nudge = " Focus next on: " + ", ".join(missing_3) + "." if missing_3 else ""
    if not (evidence or "").strip():
        return DEFAULT_DIMENSION_RECS.get(dim, "Add owner, KPI, and documentation.")
    return f"{lead}{thrust}{nudge}".strip()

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

# =================== EVIDENCE FILTERS (skip headings; ≥8 words) ===================
def _looks_like_heading(s: str) -> bool:
    t = (s or "").strip()
    if not t:
        return True
    if len(t.split()) <= 4:
        return True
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

def _is_valid_evidence(s: str) -> bool:
    t = (s or "").strip()
    if len(t.split()) < 8:
        return False
    if _looks_like_heading(t):
        return False
    return True

# =================== SEMANTIC MODELS ===================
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
def _load_model_heavy(_switch: bool = USE_HEAVY):
    if not _switch or SentenceTransformer is None:
        return (None, None)

    errors = []
    for name in [
        "sentence-transformers/all-mpnet-base-v2",
        "intfloat/e5-base-v2",
    ]:
        try:
            m = SentenceTransformer(name)
            _ = m.encode(["hello"], normalize_embeddings=True)  # force load check
            st.session_state["__heavy_model_name__"] = name
            st.session_state["__heavy_model_error__"] = ""
            return (m, name)
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")

    st.session_state["__heavy_model_name__"] = "NOT LOADED"
    st.session_state["__heavy_model_error__"] = " | ".join(errors[-3:])
    return (None, None)

def _split_sentences(text: str) -> List[str]:
    """Robust splitter with light pre-clean; filters 'tabley' lines but keeps fallback."""
    if not isinstance(text, str) or not text.strip():
        return []
    text = re.sub(r"-\n(?=\w)", "", text)        # un-hyphenate line breaks
    text = re.sub(r"\n{1,}", " ", text)          # collapse singles
    text = unicodedata.normalize("NFKC", text)   # fix ligatures

    sents = re.split(r"(?<=[\.!?])\s+", text.strip())

    def _is_tabley(s: str) -> bool:
        s = s.strip()
        if not s: return True
        dig = sum(ch.isdigit() for ch in s)
        if dig / max(1, len(s)) > 0.35: return True
        if s.count("/") > 3: return True
        toks = [t for t in re.split(r"\s+", s) if t]
        short_ratio = sum(1 for t in toks if len(t) <= 2) / max(1, len(toks))
        return short_ratio > 0.5

    keep = [s.strip() for s in sents if len(s.strip()) >= 12 and not _is_tabley(s)]
    if len(keep) < 10 and len(sents) >= 10:
        keep = [s.strip() for s in sents if len(s.strip()) >= 12]
    return keep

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

def _neighbor_adjust(best_sent: str, sents: List[str]) -> str:
    """If best sentence looks like a heading or too short, return nearest valid neighbor."""
    try:
        i = sents.index(best_sent)
    except ValueError:
        return best_sent
    if _is_valid_evidence(best_sent):
        return best_sent
    for off in (1, -1, 2, -2):
        j = i + off
        if 0 <= j < len(sents) and _is_valid_evidence(sents[j]):
            return sents[j]
    return best_sent

def _dual_stage_semantic(text: str, dim: str, kws: List[str], top_k: int = 6):
    (fast, fast_name)   = _load_model_fast()
    (heavy, heavy_name) = _load_model_heavy()

    sents = _split_sentences(text)
    if not sents:
        return 0.0, "", {"fast_sim": 0.0, "heavy_sim": 0.0, "conf": "low"}

    if REQUIRE_HEAVY and heavy is None:
        st.error("Heavy encoder is required (REQUIRE_HEAVY=1) but not loaded. Check packages/env.")
        st.stop()

    # HEAVY path
    if heavy is not None:
        if fast is not None:
            q_fast = fast.encode([_dim_query(dim, kws)], normalize_embeddings=True).astype(np.float32)[0]
            M_fast = _embed_sentences_cached(fast_name, _text_hash(text), tuple(sents))
            sims_f = (M_fast @ q_fast) if M_fast.size else np.zeros(len(sents), dtype=np.float32)
            k = min(top_k, len(sents))
            top_idx = np.argpartition(sims_f, -k)[-k:]
            top_idx = top_idx[np.argsort(sims_f[top_idx])][::-1]
            candidates = [sents[i] for i in top_idx]
        else:
            candidates = sents

        q_heavy = heavy.encode([_dim_query(dim, kws)], normalize_embeddings=True).astype(np.float32)[0]
        M_heavy = heavy.encode(candidates, normalize_embeddings=True)
        sims_h  = (M_heavy @ q_heavy)

        best_idx = int(np.argmax(sims_h))
        best_sent = _neighbor_adjust(candidates[best_idx], sents)
        mean_heavy = float(np.mean(sims_h))

        lo, hi = 0.22, 0.72
        frac = np.clip((mean_heavy - lo) / max(1e-6, (hi - lo)), 0.0, 1.0)
        score = round(4.0 * float(np.sqrt(frac)), 2)
        conf = "high" if score >= 3.2 else ("medium" if score >= 2.2 else "low")
        return float(score), best_sent, {"fast_sim": 0.0, "heavy_sim": float(np.max(sims_h)), "conf": conf}

    # FAST fallback
    if fast is None:
        return 0.0, "", {"fast_sim": 0.0, "heavy_sim": 0.0, "conf": "low"}

    qv_fast = fast.encode([_dim_query(dim, kws)], normalize_embeddings=True).astype(np.float32)[0]
    M_fast  = _embed_sentences_cached(fast_name, _text_hash(text), tuple(sents))
    sims_f  = (M_fast @ qv_fast) if M_fast.size else np.zeros(len(sents), dtype=np.float32)

    k = min(SEM_TOP_K, len(sents))
    if k <= 0:
        return 0.0, "", {"fast_sim": 0.0, "heavy_sim": 0.0, "conf": "low"}

    top_idx = np.argpartition(sims_f, -k)[-k:]
    top_idx = top_idx[np.argsort(sims_f[top_idx])][::-1]
    best_idx = int(top_idx[0])
    best_fast_sim = float(sims_f[best_idx])
    mean_top = float(np.mean(sims_f[top_idx]))

    lo, hi = 0.25, 0.70
    frac = np.clip((mean_top - lo) / max(1e-6, (hi - lo)), 0.0, 1.0)
    score = round(4.0 * float(np.sqrt(frac)), 2)

    best_sent = _neighbor_adjust(sents[best_idx], sents)

    conf = ("high" if (score >= 3.2 or best_fast_sim >= 0.63)
            else "medium" if (score >= 2.2 or best_fast_sim >= 0.55)
            else "low")

    return float(score), best_sent, {
        "fast_sim": round(best_fast_sim, 4),
        "mean_top": round(mean_top, 4),
        "heavy_sim": 0.0,
        "conf": conf
    }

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
    w = max(0.0, min(1.0, KEYWORD_WEIGHT))
    return round((1.0 - w) * semantic + w * keyword, 2)

def _cache_salt() -> str:
    return f"{st.session_state.get('band_scheme','3')}-{int(USE_HEAVY)}-{int(REQUIRE_HEAVY)}-{SEM_TOP_K}-{KEYWORD_WEIGHT}"

@st.cache_data(show_spinner=False)
def rate_document_cached(text_hash: str, text: str, salt: str) -> pd.DataFrame:
    rows = []
    scheme = st.session_state.get("band_scheme", "3-level (Gap / Moderate / Strong)")
    for dim, kws in DIMENSIONS.items():
        sem_s, best_sent, _ = _dual_stage_semantic(text, dim, kws, top_k=6)
        kw_s = _keyword_signal(text, kws)
        score = _blend_scores(sem_s, kw_s)
        band, color = assign_band(score, scheme)
        # smart, evidence-driven action
        smart_action = generate_smart_action(dim, score, best_sent, kws)
        rows.append({
            "dimension": dim,
            "score": float(score),
            "band": band,
            "color": color,
            "evidence": best_sent,
            "audit_code": AUDIT_CODES.get(dim, "-"),
            "recommendation": smart_action,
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

# =================== SCORE OVERRIDES (session-scoped; UI unchanged) ===================
_OVR_KEY = "__score_overrides__"
if _OVR_KEY not in st.session_state:
    st.session_state[_OVR_KEY] = {}  # { doc_name: { dimension: float_score } }

def _ovr_get(doc_name: str, dimension: str):
    return st.session_state[_OVR_KEY].get(doc_name, {}).get(dimension)

def _ovr_set_many(doc_name: str, pairs: List[Tuple[str, float]]):
    bucket = st.session_state[_OVR_KEY].setdefault(doc_name, {})
    for dim, val in pairs:
        try:
            v = float(val)
            if 0.0 <= v <= 4.0:
                bucket[dim] = round(v, 2)
        except Exception:
            pass

# =================== SIDEBAR / FILTERS ===================
with st.sidebar:
    st.subheader("Filters")
    present_regions = sorted([r for r in df["unicef_region"].dropna().astype(str).str.strip().unique() if r])
    regions = ["All"] + present_regions
    years = ["All"] + sorted([y for y in df["year"].dropna().astype(str).unique() if y])
    region_f = st.selectbox("Region", regions, index=0, key="rating_region")
    year_f = st.selectbox("Year", years, index=0, key="rating_year")
    st.caption("Region values are taken exactly from Normalize. Edit there before consolidating if needed.")

    st.markdown("---")
    st.subheader("Scoring display")
    band_scheme = st.radio("Banding", list(BAND_SCHEMES.keys()),
                           index=list(BAND_SCHEMES.keys()).index(DEFAULT_SCHEME),
                           horizontal=False, key="band_scheme")
    scale_mode = st.radio("Score scale", ["0–4", "0–100%"], index=0, horizontal=True, key="scale_mode")

def _apply_filters(df_in: pd.DataFrame, region: str, year: str) -> pd.DataFrame:
    out = df_in.copy()
    if region != "All":
        out = out[out["unicef_region"].astype(str) == region]
    if year != "All":
        out = out[out["year"].astype(str) == year]
    return out

fdf = _apply_filters(df, st.session_state.get("rating_region", "All"), st.session_state.get("rating_year", "All"))
if fdf.empty:
    st.info("No documents match the current filters.")
    st.stop()

# =================== SEMANTIC DIAGNOSTICS (sidebar-only) ===================
with st.sidebar.expander("Semantic diagnostics", expanded=False):
    reload_clicked = st.button("Reload models (clear cache)", use_container_width=True)
    if reload_clicked:
        try: st.cache_resource.clear()
        except Exception: pass
        st.rerun()

    st.caption(f"MAINSTREAMING_HEAVY={os.getenv('MAINSTREAMING_HEAVY')!r} • USE_HEAVY={USE_HEAVY} • REQUIRE_HEAVY={REQUIRE_HEAVY}")
    fast, fast_name = _load_model_fast()
    heavy, heavy_name = _load_model_heavy()
    st.write("Fast model:", fast_name if fast else "NOT LOADED")
    st.write("Heavy model:", heavy_name if heavy else "NOT LOADED")
    err = st.session_state.get("__heavy_model_error__", "")
    if USE_HEAVY and (heavy is None) and err:
        st.warning(f"Heavy load error → {err}")

    if not fdf.empty:
        sample_idx = st.number_input("Sample row", 0, max(0, len(fdf)-1), 0, step=1)
        sample_row = fdf.iloc[int(sample_idx)]
        sample_text = str(sample_row.get("analysis_text", ""))
        st.write("Doc:", sample_row.get("doc_name",""))
        st.write("analysis_text length:", len(sample_text))
        st.write("analysis_text hash:", _text_hash(sample_text))

        test_dim = st.selectbox("Test dimension", list(DIMENSIONS.keys()), index=0)
        sents = _split_sentences(sample_text)
        st.write("Sentence count:", len(sents))
        st.write("First sentences:", sents[:3] if sents else "—")

        score, best_sent, debug = _dual_stage_semantic(sample_text, test_dim, DIMENSIONS[test_dim], top_k=6)
        st.write("Semantic score (0–4):", score)
        st.write("Best evidence:", best_sent if best_sent else "—")
        st.write("Debug:", debug)

        try:
            if fast is not None and sents:
                q = _dim_query(test_dim, DIMENSIONS[test_dim])
                qv_fast = fast.encode([q], normalize_embeddings=True).astype(np.float32)[0]
                M_fast = _embed_sentences_cached(fast_name, _text_hash(sample_text), tuple(sents))
                sims_fast = (M_fast @ qv_fast) if M_fast.size else np.zeros(len(sents), dtype=np.float32)
                topk = min(3, len(sents))
                idx = np.argpartition(sims_fast, -topk)[-topk:]
                idx = idx[np.argsort(sims_fast[idx])][::-1]
                st.write("Top candidates:", [sents[i] for i in idx])
        except Exception:
            st.caption("Top-k preview unavailable.")
    else:
        st.info("No rows in current filter to test.")

# =================== REGION AGGREGATION (for maps; respects Normalize) ===================
UNICEF_REGION_LABELS = ["ECARO","EAPRO","ESARO","LACRO","MENARO","ROSA","WCARO","HQ","Global","Other"]

def _is_global_region(r: str) -> bool:
    r = (r or "").strip().lower()
    return r in {"global","hq","headquarters"}

def _rate_doc_once(row) -> pd.DataFrame:
    txt = str(row.get("analysis_text",""))
    if not txt:
        return pd.DataFrame(columns=["dimension","score","evidence"])
    th = _text_hash(txt)
    return rate_document_cached(th, txt, _cache_salt())[["dimension","score","evidence"]].copy()

@st.cache_data(show_spinner=False)
def compute_region_scores(df_in: pd.DataFrame,
                          global_mode: str = "exclude"  # "exclude" | "overlay" | "spread"
                          ) -> pd.DataFrame:
    df_use = df_in.copy()
    df_use["unicef_region"] = df_use["unicef_region"].astype(str).str.strip()

    gmask = df_use["unicef_region"].apply(_is_global_region)
    df_reg = df_use[~gmask].copy()
    df_glb = df_use[gmask].copy()

    if global_mode == "spread" and not df_glb.empty and not df_reg.empty:
        uniq_regs = sorted([r for r in df_reg["unicef_region"].unique().tolist() if r])
        clones = []
        for reg in uniq_regs:
            d = df_glb.copy()
            d["unicef_region"] = reg
            clones.append(d)
        if clones:
            df_reg = pd.concat([df_reg] + clones, ignore_index=True)

    scored_rows = []
    for _, row in df_reg.iterrows():
        dimdf = _rate_doc_once(row)
        if dimdf.empty:
            continue
        dimdf["unicef_region"] = row.get("unicef_region","")
        dimdf["doc_name"] = row.get("doc_name","")
        scored_rows.append(dimdf)

    if not scored_rows:
        return pd.DataFrame(columns=["unicef_region","dimension","score","n_docs","band","priority"])

    long = pd.concat(scored_rows, ignore_index=True)
    agg = long.groupby(["unicef_region","dimension"], as_index=False).agg(
        score=("score","mean"), n_docs=("doc_name","nunique")
    )
    agg["unicef_region"] = pd.Categorical(agg["unicef_region"], UNICEF_REGION_LABELS, ordered=False)
    agg = agg.sort_values(["unicef_region","dimension"]).reset_index(drop=True)
    agg["band"] = agg["score"].apply(lambda s: assign_band(s, st.session_state.get("band_scheme", DEFAULT_SCHEME))[0])
    agg["priority"] = agg["score"].apply(lambda s: priority_from_avg(float(s), st.session_state.get("band_scheme", DEFAULT_SCHEME)))
    return agg

@st.cache_data(show_spinner=False)
def compute_global_overlay(df_in: pd.DataFrame) -> pd.DataFrame:
    g = df_in[df_in["unicef_region"].apply(_is_global_region)].copy()
    if g.empty:
        return pd.DataFrame(columns=["dimension","score","n_docs","band","priority"])
    rows = []
    for _, row in g.iterrows():
        d = _rate_doc_once(row)
        if d.empty: continue
        d["doc_name"] = row.get("doc_name",""); rows.append(d)
    if not rows:
        return pd.DataFrame(columns=["dimension","score","n_docs","band","priority"])
    long = pd.concat(rows, ignore_index=True)
    out = long.groupby("dimension", as_index=False).agg(score=("score","mean"), n_docs=("doc_name","nunique"))
    out["band"] = out["score"].apply(lambda s: assign_band(s, st.session_state.get("band_scheme", DEFAULT_SCHEME))[0])
    out["priority"] = out["score"].apply(lambda s: priority_from_avg(float(s), st.session_state.get("band_scheme", DEFAULT_SCHEME)))
    return out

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
            dim_df = rate_document_cached(th, text, _cache_salt())
            one = dim_df[dim_df["dimension"] == sel_criteria].iloc[0]

            # Apply override if present (doc_name + dimension)
            docname = str(row.get("doc_name", ""))
            ovr = _ovr_get(docname, sel_criteria)
            score_val = float(one["score"]) if ovr is None else float(ovr)
            band, color = assign_band(score_val, st.session_state["band_scheme"])

            per_doc_rows.append({
                "doc_name": docname,
                "doc_type": str(row.get("doc_type", "")),
                "country": str(row.get("country", "")),
                "unicef_region": str(row.get("unicef_region", "")),
                "year": str(row.get("year", "")),
                "score": score_val,
                "band": str(band),
                "color": str(color),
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
        st.write(f"**Audit code:** {AUDIT_CODES.get(sel_criteria,'-')}  |  **Suggested action:** {DIMENSIONS.get(sel_criteria) and '' or ''}")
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

    # ===== Interactive map (countries or regions) =====
    if sel_criteria != "Policy & Strategy Integration":
        non_global = crit_df[~crit_df["unicef_region"].apply(_is_global_region)].copy()
        non_global["country"] = non_global["country"].astype(str).str.strip()

        if not non_global.empty:
            country_scores = (
                non_global[non_global["country"] != ""]
                .groupby("country", as_index=False)
                .agg(score=("score", "mean"))
            )

            if px is not None and not country_scores.empty and len(country_scores) >= 3:
                st.markdown(f"#### Interactive country map • {sel_criteria}")
                try:
                    fig = px.choropleth(
                        country_scores,
                        locations="country",
                        locationmode="country names",
                        color="score",
                        range_color=(0, 4),
                        color_continuous_scale="Blues",
                        labels={"score": "Score (0–4)"},
                    )
                    fig.update_layout(
                        coloraxis_colorbar={"title": "Score (0–4)"},
                        margin=dict(l=0, r=0, t=0, b=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    st.info("Country map unavailable (name mismatch). Falling back to region view.")
                    country_scores = pd.DataFrame()  # trigger region fallback

            if (px is None or country_scores.empty) and pdk is not None:
                st.markdown(f"#### Interactive region map • {sel_criteria}")
                REGION_COORDS = {
                    "ECARO": (47.0, 30.0),
                    "EAPRO": (10.0, 115.0),
                    "ESARO": (-6.0, 38.0),
                    "LACRO": (-15.0, -60.0),
                    "MENARO": (26.0, 30.0),
                    "ROSA": (23.0, 79.0),
                    "WCARO": (8.0, -1.0),
                }
                reg_scores = (
                    non_global.groupby("unicef_region", as_index=False)
                    .agg(score=("score", "mean"))
                )
                reg_scores = reg_scores[reg_scores["unicef_region"].isin(REGION_COORDS.keys())].copy()
                if not reg_scores.empty:
                    reg_scores["lat"] = reg_scores["unicef_region"].map(lambda r: REGION_COORDS[r][0])
                    reg_scores["lon"] = reg_scores["unicef_region"].map(lambda r: REGION_COORDS[r][1])
                    layer = pdk.Layer(
                        "ScatterplotLayer",
                        reg_scores,
                        get_position='[lon, lat]',
                        get_radius="(score / 4) * 1.2e6",
                        get_fill_color='[28,171,226,160]',
                        pickable=True,
                    )
                    view = pdk.ViewState(latitude=10, longitude=10, zoom=1.2)
                    tooltip = {"text": "{unicef_region}: {score}"}
                    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tooltip))
            elif px is None and pdk is None:
                st.caption("Mapping libraries not available. Install `plotly` or `pydeck` to enable maps.")
    else:
        st.caption("Map hidden for Policy & Strategy Integration.")

    # Detailed table + download
    st.markdown("#### Documents (evidence & recommendation)")
    show = crit_df.copy()
    show["score_display"] = show["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
    show_cols = ["doc_name","country","unicef_region","year","score","score_display","band","evidence","recommendation","audit_code"]
    st.dataframe(show[show_cols].rename(columns={
        "doc_name":"Document",
        "country":"Country",
        "unicef_region":"Region",
        "year":"Year",
        "score":"Score (0–4)",
        "score_display":"Score (display)",
        "band":"Band",
        "evidence":"Best evidence",
        "recommendation":"Suggested action",
        "audit_code":"Audit code"
    }), use_container_width=True, hide_index=True)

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
            ddf = rate_document_cached(th, text, _cache_salt())
            agg_frames.append(ddf)
    if agg_frames:
        all_dim = pd.concat(agg_frames, ignore_index=True)
        grouped = all_dim.groupby("dimension", as_index=False).agg(score=("score","mean"))
        grouped["band"] = grouped["score"].apply(lambda x: assign_band(x, st.session_state["band_scheme"])[0])
        grouped["color"] = grouped["score"].apply(lambda x: assign_band(x, st.session_state["band_scheme"])[1])

        c = alt.Chart(grouped).mark_bar().encode(
            x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Score (0–4)"),
            y=alt.Y('dimension:N', sort='-x', title="Dimension"),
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
            title_s = "Top strengths" if not strengths.empty else "Highest scoring (no Strong yet)"
            ts = (strengths if not strengths.empty else grouped.sort_values("score", ascending=False).head(3))[["dimension","score"]].copy()
            ts["score"] = ts["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
            ts = ts.rename(columns={"dimension": "Dimension", "score": "Score"})
            st.markdown(f"#### {title_s}")
            st.table(ts)

        with s2:
            gaps_label = "Gap" if st.session_state["band_scheme"].startswith("3-level") else "Weak"
            gaps = grouped[grouped["band"] == gaps_label]
            title_g = "Top gaps" if not gaps.empty else f"Lowest scoring (no {gaps_label})"
            tg = (gaps if not gaps.empty else grouped.sort_values("score").head(3))[["dimension","score"]].copy()
            tg["score"] = tg["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
            tg = tg.rename(columns={"dimension": "Dimension", "score": "Score"})
            st.markdown(f"#### {title_g}")
            st.table(tg)

        rec_df = grouped.copy()
        rec_df["priority"] = rec_df["score"].apply(lambda s: priority_from_avg(s, st.session_state["band_scheme"]))
        rec_df["score_display"] = rec_df["score"].apply(lambda s: to_display(s, st.session_state["scale_mode"]))
        # dynamic overall recommendations (no evidence at this level; still guided by keywords + score)
        rec_df["recommendation"] = rec_df.apply(
            lambda r: generate_smart_action(
                r["dimension"], float(r["score"]), "", DIMENSIONS.get(r["dimension"], [])
            ),
            axis=1
        )
        rec_df["audit_code"] = rec_df["dimension"].apply(lambda d: AUDIT_CODES.get(d, "-"))
        st.markdown("#### Recommended focus actions")
        st.dataframe(rec_df[["dimension","score_display","band","priority","recommendation","audit_code"]]
                     .rename(columns={
                         "dimension":"Dimension",
                         "score_display":"Score",
                         "band":"Band",
                         "priority":"Priority",
                         "recommendation":"Recommendation",
                         "audit_code":"Audit code"
                     }),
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
        dim_df = rate_document_cached(th, text, _cache_salt())

        # Apply overrides if any for this document
        overrides = st.session_state[_OVR_KEY].get(meta.get("doc_name",""), {})
        if overrides:
            dim_df["score"] = dim_df.apply(
                lambda r: float(overrides.get(str(r["dimension"]), r["score"])), axis=1
            )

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
    st.dataframe(show[show_cols].rename(columns={
        "audit_code":"Audit code",
        "dimension":"Dimension",
        "score":"Score (0–4)",
        "score_display":"Score (display)",
        "band":"Band",
        "evidence":"Best evidence",
        "recommendation":"Suggested action"
    }), use_container_width=True, hide_index=True)

    chart = alt.Chart(dim_df).mark_bar().encode(
        x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Score (0–4)"),
        y=alt.Y('dimension:N', sort='-x', title="Dimension"),
        color=alt.Color('band:N', scale=alt.Scale(
            domain=[b[0] for b in BAND_SCHEMES[st.session_state["band_scheme"]]],
            range=[b[3] for b in BAND_SCHEMES[st.session_state["band_scheme"]]]
        )),
        tooltip=['dimension','band','score']
    ).properties(height=280)
    st.altair_chart(chart, use_container_width=True)

    # ===== Override scores (session-only; interface preserved via expander) =====
    with st.expander("Override scores (optional)", expanded=False):
        # Primary editor path (modern Streamlit)
        edit_failed = False
        edited = None
        try:
            edit_df = dim_df[["dimension","score","evidence"]].copy()
            edit_df["Override (0–4)"] = [ _ovr_get(meta.get("doc_name",""), d) for d in edit_df["dimension"] ]
            edited = st.data_editor(
                edit_df.rename(columns={"dimension":"Dimension","score":"Current score","evidence":"Best evidence"}),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Current score": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=4.0, step=0.05, disabled=True),
                    "Override (0–4)": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=4.0, step=0.05),
                    "Best evidence": st.column_config.TextColumn(width="large", disabled=True),
                }
            )
        except Exception:
            edit_failed = True
            st.caption("Inline table editor unavailable on this Streamlit version — using fallback sliders below.")

        # Fallback path (legacy-friendly): sliders per dimension
        pairs_from_fallback: List[Tuple[str, float]] = []
        if edit_failed:
            for _, r in dim_df.iterrows():
                dim = str(r["dimension"])
                cur = float(r["score"])
                default = _ovr_get(meta.get("doc_name",""), dim)
                with st.container():
                    st.write(f"**{dim}** — current: {cur:.2f}")
                    val = st.slider(
                        f"Override (0–4) — {dim}",
                        min_value=0.0, max_value=4.0, value=float(default if default is not None else cur),
                        step=0.05, key=f"ovr_{meta.get('doc_name','')}_{dim}"
                    )
                    if val != cur:
                        pairs_from_fallback.append((dim, float(val)))

        if st.button("Apply overrides", type="primary"):
            pairs: List[Tuple[str, float]] = []
            if not edit_failed and edited is not None:
                for _, r in edited.iterrows():
                    val = r.get("Override (0–4)")
                    if pd.notna(val):
                        pairs.append((str(r["Dimension"]), float(val)))
            else:
                pairs = pairs_from_fallback

            if pairs:
                _ovr_set_many(meta.get("doc_name",""), pairs)
                st.success("Overrides applied to this document.")
                st.rerun()
            else:
                st.info("No override values entered.")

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
    "Regions are taken exactly from Normalize. For semantic scoring, install `sentence-transformers` and `torch`. "
    "Set MAINSTREAMING_HEAVY=1 to enable heavy re-ranking; set REQUIRE_HEAVY=1 to enforce it and stop if missing. "
    "Tune SEM_TOP_K (default 8) and KEYWORD_WEIGHT (default 0.25) via environment variables. "
    "Install `plotly` or `pydeck` for interactive maps."
)
