# pages/3_📈_Summary.py
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="Summary • Cross-Session Reports", page_icon="📈", layout="wide")

import os, re, io, zipfile, base64, unicodedata, datetime as dt
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import pandas as pd
import numpy as np
import altair as alt
import matplotlib.pyplot as plt

# Optional exports (Word/PPT)
try:
    from docx import Document
    from docx.shared import Pt, Inches
    DOCX_OK = True
except Exception:
    DOCX_OK = False

try:
    from pptx import Presentation
    from pptx.util import Inches as PPTInches, Pt as PPTPt
    from pptx.enum.text import PP_ALIGN
    PPTX_OK = True
except Exception:
    PPTX_OK = False

# =================== CONSTANTS (reuse from Rating) ===================
DIMENSIONS = [
    "Leadership & Accountability",
    "Policy & Strategy Integration",
    "Data & Evidence",
    "Participation & Inclusion",
    "Resources & Capacities",
    "Partnerships",
    "Monitoring, Reporting & Learning",
    "Safeguards / Do No Harm",
]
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

def _slug(s: str, maxlen: int = 64) -> str:
    import unicodedata, re
    s = unicodedata.normalize("NFKD", (s or "")).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s[:maxlen] or "file"

def infer_stream(row) -> str:
    t = f"{row.get('doc_type','')} {row.get('doc_name','')}".lower()
    if re.search(r"(country programme|cpd\b)", t): return "CountryProgramme"
    if re.search(r"(procedure|standard|policy|strategy|safeguard|guidance|branding|information management|communication|comms)", t): return "Communication"
    return "Other"

def build_filename(stream: str, view: str, focus: str, region: str, year: str, band_scheme: str, ext: str) -> str:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M")
    band = "3band" if "3-level" in band_scheme else "4band"
    return f"{_slug(stream)}-{_slug(view)}-{_slug(focus)}-{_slug(region or 'All')}-{_slug(year or 'All')}-{band}-{ts}.{ext}"

# =================== LOADING SESSIONS ===================
def _read_any(path: Path) -> Optional[pd.DataFrame]:
    try:
        if path.suffix.lower()==".parquet":
            return pd.read_parquet(path)
        elif path.suffix.lower()==".csv":
            return pd.read_csv(path)
    except Exception:
        return None
    return None

@st.cache_data(show_spinner=False)
def load_sessions(session_dir: str) -> pd.DataFrame:
    """Load all ratings session files (csv/parquet) into a single frame."""
    p = Path(session_dir)
    if not p.exists():
        return pd.DataFrame()
    frames = []
    for f in sorted(p.glob("*.parquet")) + sorted(p.glob("*.csv")):
        if "rating" in f.name or "ratings" in f.name:  # soft filter
            df = _read_any(f)
            if df is None or df.empty: continue
            # standardize likely columns
            cols = {c.lower(): c for c in df.columns}
            # promote to expected names
            def pick(*names):
                for n in names:
                    if n in df.columns: return n
                    if n.lower() in cols: return cols[n.lower()]
                return None
            # we expect at minimum: doc_name, doc_type, country, unicef_region, year, dimension, score/band, evidence
            # add missing placeholders
            for req in ["doc_name","doc_type","country","unicef_region","year","dimension","score","band","evidence","recommendation"]:
                if pick(req) is None:
                    df[req] = ""
                elif req!="score":
                    df.rename(columns={pick(req): req}, inplace=True)
            # score cast
            sname = pick("score","score_0_4")
            df.rename(columns={sname:"score"}, inplace=True)
            df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
            # session timestamp
            if pick("scored_at","exported_at") is None:
                df["scored_at"] = dt.datetime.utcnow().isoformat()
            else:
                df.rename(columns={pick("scored_at","exported_at"):"scored_at"}, inplace=True)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    all_df = pd.concat(frames, ignore_index=True)
    # derive stream
    all_df["stream"] = all_df.apply(infer_stream, axis=1)
    # clean year to str
    all_df["year"] = all_df["year"].astype(str)
    # priority per row (optional)
    return all_df

# =================== SIDEBAR ===================
with st.sidebar:
    st.subheader("Data")
    session_dir = st.text_input("Sessions folder", value="sessions")
    df = load_sessions(session_dir)
    if df.empty:
        st.warning("No session files found in the folder. Export from the Rating page first.")
    streams = ["All"] + sorted(df["stream"].dropna().unique().tolist()) if not df.empty else ["All"]
    regions = ["All"] + sorted(x for x in df["unicef_region"].fillna("").unique().tolist() if x) if not df.empty else ["All"]
    years = ["All"] + sorted(x for x in df["year"].fillna("").unique().tolist() if x) if not df.empty else ["All"]
    doc_types = ["All"] + sorted(x for x in df["doc_type"].fillna("").unique().tolist() if x) if not df.empty else ["All"]

    sel_stream = st.selectbox("Stream", streams, index=0)
    sel_region = st.selectbox("Region", regions, index=0)
    sel_year = st.selectbox("Year", years, index=0)
    sel_doc_type = st.selectbox("Doc type", doc_types, index=0)

    st.markdown("---")
    st.subheader("Scoring display")
    band_scheme = st.radio("Banding", list(BAND_SCHEMES.keys()),
                           index=list(BAND_SCHEMES.keys()).index(DEFAULT_SCHEME))
    scale_mode = st.radio("Score scale", ["0–4", "0–100%"], index=0, horizontal=True)

def to_display(score: float, scale: str) -> str:
    return f"{score:.2f}" if scale == "0–4" else f"{round(score/4*100):d}%"

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if sel_stream != "All": out = out[out["stream"] == sel_stream]
    if sel_region != "All": out = out[out["unicef_region"].astype(str) == sel_region]
    if sel_year != "All": out = out[out["year"].astype(str) == sel_year]
    if sel_doc_type != "All": out = out[out["doc_type"].astype(str) == sel_doc_type]
    return out

st.title("Summary")
st.caption("Cross-session roll-ups, comparisons, and one-click Word/PPT exports.")

if df.empty:
    st.stop()

fdf = apply_filters(df)
st.write(f"**Loaded rows:** {len(df):,}  |  **After filters:** {len(fdf):,}")

# =================== VIEW TABS ===================
tab_exec, tab_crit, tab_doc = st.tabs(["Executive Summary", "By criteria", "By document"])

# ---------- Executive Summary ----------
with tab_exec:
    # average per dimension across all docs in view
    g = fdf.groupby("dimension", as_index=False).agg(score=("score","mean"))
    if g.empty:
        st.info("No data in current view.")
    else:
        g["band"] = g["score"].apply(lambda s: assign_band(s, band_scheme)[0])
        g["color"] = g["score"].apply(lambda s: assign_band(s, band_scheme)[1])
        g = g.sort_values("score", ascending=False)

        # Overall bar
        ch = alt.Chart(g).mark_bar().encode(
            x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Avg score (0–4)"),
            y=alt.Y('dimension:N', sort='-x'),
            color=alt.Color('band:N',
                scale=alt.Scale(domain=[b[0] for b in BAND_SCHEMES[band_scheme]],
                                range=[b[3] for b in BAND_SCHEMES[band_scheme]])),
            tooltip=['dimension','band','score']
        ).properties(height=320)
        st.altair_chart(ch, use_container_width=True)

        # Strengths / gaps
        strengths = g[g["band"]=="Strong"]
        gaps_label = "Gap" if band_scheme.startswith("3-level") else "Weak"
        gaps = g[g["band"]==gaps_label]

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Top strengths**" if not strengths.empty else "**Highest scoring (no Strong yet)**")
            s_tbl = (strengths if not strengths.empty else g).head(3)[["dimension","score"]].copy()
            s_tbl["score"] = s_tbl["score"].apply(lambda s: to_display(s, scale_mode))
            st.table(s_tbl)
        with c2:
            st.markdown("**Top gaps**" if not gaps.empty else "**Lowest scoring (no Gap/Weak)**")
            g_tbl = (gaps if not gaps.empty else g.sort_values("score")).head(3)[["dimension","score"]].copy()
            g_tbl["score"] = g_tbl["score"].apply(lambda s: to_display(s, scale_mode))
            st.table(g_tbl)

        # Heatmap by Region or Doc type
        st.markdown("### Heatmap")
        axis = st.radio("Breakdown by", ["unicef_region","doc_type"], horizontal=True)
        h = fdf.groupby([axis,"dimension"], as_index=False).agg(score=("score","mean"))
        # pivot for display
        pivot = h.pivot(index="dimension", columns=axis, values="score").reindex(DIMENSIONS)
        st.dataframe(pivot.round(2), use_container_width=True)

        # ======== Exports (Executive Summary) ========
        def make_bar_png(df_in: pd.DataFrame) -> bytes:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            dd = df_in.sort_values("score")
            ax.barh(dd["dimension"], dd["score"])
            ax.set_xlim(0,4); ax.set_xlabel("Avg score (0–4)")
            ax.set_title("Average by criterion")
            plt.tight_layout()
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=180); plt.close(fig)
            return buf.getvalue()

        def make_heatmap_png(piv: pd.DataFrame) -> bytes:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            data = piv.values.astype(float)
            im = ax.imshow(data, aspect="auto")
            ax.set_yticks(np.arange(len(piv.index))); ax.set_yticklabels(piv.index)
            ax.set_xticks(np.arange(len(piv.columns))); ax.set_xticklabels(piv.columns, rotation=45, ha="right")
            ax.set_title("Heatmap (avg score)")
            fig.colorbar(im, ax=ax)
            plt.tight_layout()
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=180); plt.close(fig)
            return buf.getvalue()

        # Narrative paragraph
        avg_all = fdf["score"].mean() if not fdf.empty else 0.0
        prio_all = priority_from_avg(float(avg_all), band_scheme)
        exec_paragraph = (
            f"Across {len(fdf['doc_name'].unique())} documents in view, the average criterion score is "
            f"{avg_all:.2f} ({prio_all} priority). "
            f"Top strength(s): {', '.join(strengths['dimension'].tolist()) or '—'}. "
            f"Top gap(s): {', '.join(gaps['dimension'].tolist()) or '—'}."
        )

        # Build files
        stream_for_name = sel_stream if sel_stream!="All" else "All"
        focus = "all-criteria"
        csv_name  = build_filename(stream_for_name, "overall", focus, sel_region, sel_year, band_scheme, "csv")
        docx_name = build_filename(stream_for_name, "overall", focus, sel_region, sel_year, band_scheme, "docx" if DOCX_OK else "txt")
        pptx_name = build_filename(stream_for_name, "overall", focus, sel_region, sel_year, band_scheme, "pptx" if PPTX_OK else "zip")

        # CSV export (flattened)
        out_csv = g.copy()
        out_csv.insert(0, "criteria", out_csv.pop("dimension"))
        out_csv["average"] = out_csv["score"]; out_csv.drop(columns=["score"], inplace=True)
        out_csv["band"] = out_csv["band"]
        csv_bytes = out_csv.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV (Executive Summary)", data=csv_bytes, file_name=csv_name, mime="text/csv")

        # Word export (with charts)
        bar_png = make_bar_png(g)
        heat_png = make_heatmap_png(pivot.fillna(0.0))

        def make_docx_exec() -> bytes:
            if not DOCX_OK:
                txt = f"Executive Summary\n\n{exec_paragraph}\n\n{out_csv.to_csv(index=False)}"
                return txt.encode("utf-8")
            doc = Document()
            styles = doc.styles["Normal"].font; styles.name = "Calibri"; styles.size = Pt(11)
            doc.add_heading("Executive Summary", 0)
            sub = f"Stream: {sel_stream} | Region: {sel_region} | Year: {sel_year} | Band: {'3' if band_scheme.startswith('3-') else '4'}"
            doc.add_paragraph(sub)
            doc.add_paragraph(exec_paragraph)
            doc.add_heading("Average by criterion", level=1)
            doc.add_picture(io.BytesIO(bar_png), width=Inches(6.5))
            doc.add_heading("Heatmap", level=1)
            doc.add_picture(io.BytesIO(heat_png), width=Inches(6.5))
            # Table
            doc.add_heading("Details", level=1)
            cols = ["criteria","average","band"]
            t = doc.add_table(rows=1, cols=len(cols))
            for i,c in enumerate(cols): t.rows[0].cells[i].text = c
            tmp = out_csv[cols].copy()
            for _, r in tmp.iterrows():
                cells = t.add_row().cells
                for i,c in enumerate(cols):
                    cells[i].text = str(r[c])
            bio = io.BytesIO(); doc.save(bio); return bio.getvalue()

        doc_bytes = make_docx_exec()
        st.download_button("Download Word (Executive Summary)", data=doc_bytes, file_name=docx_name,
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document" if DOCX_OK else "text/plain")

        # PPT export
        def make_pptx_exec() -> bytes:
            if not PPTX_OK:
                # simple ZIP fallback with PNGs
                zbuf = io.BytesIO()
                with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as z:
                    z.writestr("average_bar.png", bar_png)
                    z.writestr("heatmap.png", heat_png)
                    z.writestr("summary.txt", exec_paragraph.encode("utf-8"))
                return zbuf.getvalue()
            prs = Presentation()
            # Title slide
            s = prs.slides.add_slide(prs.slide_layouts[0])
            s.shapes.title.text = "Executive Summary"
            s.placeholders[1].text = f"Stream: {sel_stream} | Region: {sel_region} | Year: {sel_year}\n{exec_paragraph}"
            # Bar slide
            s2 = prs.slides.add_slide(prs.slide_layouts[5])
            s2.shapes.title.text = "Average by criterion"
            left, top = PPTInches(1), PPTInches(1.5)
            pic = s2.shapes.add_picture(io.BytesIO(bar_png), left, top, width=PPTInches(8))
            # Heatmap slide
            s3 = prs.slides.add_slide(prs.slide_layouts[5])
            s3.shapes.title.text = "Heatmap"
            s3.shapes.add_picture(io.BytesIO(heat_png), PPTInches(1), PPTInches(1.5), width=PPTInches(8))
            bio = io.BytesIO(); prs.save(bio); return bio.getvalue()

        ppt_bytes = make_pptx_exec()
        st.download_button("Download PPT (Executive Summary)",
                           data=ppt_bytes, file_name=pptx_name,
                           mime="application/vnd.openxmlformats-officedocument.presentationml.presentation" if PPTX_OK else "application/zip")

# ---------- By Criteria ----------
with tab_crit:
    sel_crit = st.selectbox("Criteria", DIMENSIONS, index=0, key="summary_sel_crit")
    dfc = fdf[fdf["dimension"]==sel_crit].copy()
    if dfc.empty:
        st.info("No rows for this criterion in current view.")
    else:
        dfc = dfc.sort_values("score", ascending=False)
        dfc["band"] = dfc["score"].apply(lambda s: assign_band(s, band_scheme)[0])
        avg_score = dfc["score"].mean()
        prio = priority_from_avg(float(avg_score), band_scheme)

        st.metric("Average score", to_display(avg_score, scale_mode))
        st.write(f"**Priority:** {prio}")

        ch = alt.Chart(dfc).mark_bar().encode(
            x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Score (0–4)"),
            y=alt.Y('doc_name:N', sort='-x', title='Document'),
            color=alt.Color('band:N')
        ).properties(height=min(500, 22*len(dfc)+60))
        st.altair_chart(ch, use_container_width=True)

        # Evidence paragraph (one bullet per doc)
        def evidence_paragraph_by_criteria(crit_df: pd.DataFrame) -> str:
            lines = []
            for _, r in crit_df.iterrows():
                ev = str(r.get("evidence","")).strip()
                if not ev: continue
                lines.append(f"- {r['doc_name']}: {ev.rstrip('.')}.")
            return "\n".join(lines) or "- No explicit evidence sentences were detected."

        para_text = evidence_paragraph_by_criteria(dfc)

        # Table & downloads
        show_cols = ["doc_name","doc_type","country","unicef_region","year","score","band","evidence","recommendation"]
        st.dataframe(dfc[show_cols], use_container_width=True, hide_index=True)

        # Exports
        stream_for_name = sel_stream if sel_stream!="All" else "All"
        csv_name  = build_filename(stream_for_name, "by-criteria", CRIT_SHORT[sel_crit], sel_region, sel_year, band_scheme, "csv")
        docx_name = build_filename(stream_for_name, "by-criteria", CRIT_SHORT[sel_crit], sel_region, sel_year, band_scheme, "docx" if DOCX_OK else "txt")

        st.download_button("Download CSV (this criteria)",
                           data=dfc[show_cols].to_csv(index=False).encode("utf-8"),
                           file_name=csv_name, mime="text/csv")

        def make_docx_bycrit() -> bytes:
            if not DOCX_OK:
                txt = f"{sel_crit}\nPriority: {prio}\n\n{para_text}\n\n{dfc[show_cols].to_csv(index=False)}"
                return txt.encode("utf-8")
            doc = Document()
            styles = doc.styles["Normal"].font; styles.name="Calibri"; styles.size=Pt(11)
            doc.add_heading(f"By criteria — {sel_crit}", 0)
            doc.add_paragraph(f"Region: {sel_region} | Year: {sel_year} | Average: {avg_score:.2f} | Priority: {prio}")
            doc.add_heading("Evidence (narrative)", level=1)
            for line in para_text.splitlines():
                if line.strip(): doc.add_paragraph(line)
            doc.add_heading("Details", level=1)
            cols = show_cols
            t = doc.add_table(rows=1, cols=len(cols))
            for i,c in enumerate(cols): t.rows[0].cells[i].text = c
            for _, r in dfc[cols].iterrows():
                cells = t.add_row().cells
                for i,c in enumerate(cols):
                    cells[i].text = str(r[c])
            bio = io.BytesIO(); doc.save(bio); return bio.getvalue()

        st.download_button("Download Word (with evidence)", data=make_docx_bycrit(),
                           file_name=docx_name,
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document" if DOCX_OK else "text/plain")

# ---------- By Document ----------
with tab_doc:
    docs = sorted(fdf["doc_name"].dropna().astype(str).unique().tolist())
    if not docs:
        st.info("No documents in current view.")
        st.stop()
    sel_doc = st.selectbox("Document", docs, index=0, key="summary_sel_doc")
    dfd = fdf[fdf["doc_name"]==sel_doc].copy()
    if dfd.empty:
        st.info("No rows for this document in current view.")
    else:
        bydim = dfd.groupby("dimension", as_index=False).agg(score=("score","mean"),
                                                             evidence=("evidence","first"),
                                                             recommendation=("recommendation","first"))
        bydim["band"] = bydim["score"].apply(lambda s: assign_band(s, band_scheme)[0])
        overall = float(bydim["score"].mean())
        prio = priority_from_avg(overall, band_scheme)

        left, right = st.columns([2,1])
        with left:
            meta = dfd.iloc[0]
            st.markdown(f"**Type:** {meta.get('doc_type','')} | **Country:** {meta.get('country','')} | **Region:** {meta.get('unicef_region','')} | **Year:** {meta.get('year','')}")
        with right:
            st.metric("Overall score", to_display(overall, scale_mode))
            st.caption(f"Priority: {prio}")

        ch = alt.Chart(bydim).mark_bar().encode(
            x=alt.X('score:Q', scale=alt.Scale(domain=[0,4]), title="Score (0–4)"),
            y=alt.Y('dimension:N', sort='-x'),
            color=alt.Color('band:N')
        ).properties(height=300)
        st.altair_chart(ch, use_container_width=True)

        # Evidence paragraph (one bullet per dimension)
        def evidence_paragraph_by_document(dim_df: pd.DataFrame) -> str:
            lines = []
            for _, r in dim_df.sort_values("dimension").iterrows():
                ev = str(r.get("evidence","")).strip()
                if not ev: continue
                lines.append(f"- {r['dimension']}: {ev.rstrip('.')}.")
            return "\n".join(lines) or "- No explicit evidence sentences were detected."
        para_text = evidence_paragraph_by_document(bydim)

        show_cols = ["dimension","score","band","evidence","recommendation"]
        st.dataframe(bydim[show_cols], use_container_width=True, hide_index=True)

        # Exports
        stream_for_name = infer_stream(dfd.iloc[0].to_dict())
        csv_name  = build_filename(stream_for_name, "by-document", sel_doc, dfd.iloc[0]["unicef_region"], dfd.iloc[0]["year"], band_scheme, "csv")
        docx_name = build_filename(stream_for_name, "by-document", sel_doc, dfd.iloc[0]["unicef_region"], dfd.iloc[0]["year"], band_scheme, "docx" if DOCX_OK else "txt")

        st.download_button("Download CSV (this document)",
                           data=bydim[show_cols].to_csv(index=False).encode("utf-8"),
                           file_name=csv_name, mime="text/csv")

        def make_docx_bydoc() -> bytes:
            if not DOCX_OK:
                txt = f"{sel_doc}\nOverall {overall:.2f} ({prio})\n\n{para_text}\n\n{bydim[show_cols].to_csv(index=False)}"
                return txt.encode("utf-8")
            doc = Document()
            styles = doc.styles["Normal"].font; styles.name = "Calibri"; styles.size = Pt(11)
            doc.add_heading(f"By document — {sel_doc}", 0)
            doc.add_paragraph(f"Overall {overall:.2f} ({prio}) | Region: {dfd.iloc[0]['unicef_region']} | Year: {dfd.iloc[0]['year']}")
            # chart image
            fig, ax = plt.subplots(figsize=(8, 4.5))
            dd = bydim.sort_values("score")
            ax.barh(dd["dimension"], dd["score"])
            ax.set_xlim(0,4); ax.set_xlabel("Score (0–4)"); ax.set_title("Scores by criterion")
            plt.tight_layout()
            bar_png = io.BytesIO(); fig.savefig(bar_png, format="png", dpi=180); plt.close(fig)
            bar_png.seek(0)
            doc.add_picture(bar_png, width=Inches(6.5))
            # narrative
            doc.add_heading("Evidence (narrative)", level=1)
            for line in para_text.splitlines():
                if line.strip(): doc.add_paragraph(line)
            # table
            doc.add_heading("Details", level=1)
            cols = show_cols
            t = doc.add_table(rows=1, cols=len(cols))
            for i,c in enumerate(cols): t.rows[0].cells[i].text = c
            for _, r in bydim[cols].iterrows():
                cells = t.add_row().cells
                for i,c in enumerate(cols):
                    cells[i].text = str(r[c])
            bio = io.BytesIO(); doc.save(bio); return bio.getvalue()

        st.download_button("Download Word (with evidence)", data=make_docx_bydoc(),
                           file_name=docx_name,
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document" if DOCX_OK else "text/plain")

# ============== FOOTNOTE ==============
st.caption(
    "Notes: Priority = band-based mapping of averages (same thresholds as Rating page). "
    "Executive Summary exports include a bar chart and heatmap in Word/PPT. "
    "Charts in-app use Altair; exported images are generated with Matplotlib for reliability."
)
