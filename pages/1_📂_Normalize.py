# pages/1_📂_Normalize.py
import streamlit as st
st.set_page_config(page_title="Normalize • Criteria Assessment", page_icon="📂", layout="wide")

import os, re, base64, tempfile
from pathlib import Path
import pandas as pd

# NEW: dataset guard (auto-clear data caches when uploads change)
try:
    from utils.session_data_guard import compute_dataset_id, ensure_fresh_dataset
except Exception:
    # Soft fallback if helper isn't present yet (won't break the page)
    def compute_dataset_id(*, consolidated_path: str | None = None, uploaded_files=None) -> str:
        return ""
    def ensure_fresh_dataset(dataset_id: str) -> bool:
        return False

# =================== SETTINGS ===================
SHOW_DIAGNOSTICS = False  # set True if you want sidebar debug info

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
            <div style="font-weight:800; font-size:1.8rem; line-height:1.1;">Normalize</div>
            <div style="font-size:0.95rem; opacity:0.85;">
              Upload → set metadata → pick Mode A/B or Auto → choose your analysis column.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )
header()

# =================== GUARDED IMPORTS ===================
parse_err = norm_err = None
try:
    from src.parsing import parse_file, detect_year, simple_country_guess
    try:
        from src.parsing import get_ocr_status as _get_ocr_status
        def get_ocr_status(): return _get_ocr_status()
    except Exception:
        def get_ocr_status():
            return {"ocr_available":"unknown","tesseract_cmd":"","tesseract_version":"","pillow_version":"","why_not":"parsing.get_ocr_status not found"}
except Exception as e:
    parse_err = e

try:
    from src.normalize import (
        build_mode_a_row,
        build_mode_b_rows,
        build_auto_row,
        SYSTEM_ALIASES,
    )
    from src.normalize import CANONICALS as _CANONICALS  # fallback names
except Exception as e:
    norm_err = e

if parse_err or norm_err:
    st.error("Startup error: a module failed to import.")
    if parse_err: st.exception(parse_err)
    if norm_err:  st.exception(norm_err)
    st.stop()

# Safe copy + fallback for Mode A options if SYSTEM_ALIASES is empty
_SYSTEM_ALIASES_SAFE = dict(SYSTEM_ALIASES) if isinstance(SYSTEM_ALIASES, dict) else {}
_DEFAULT_A_OPTIONS = ["Full Text"] + list(_CANONICALS)
def _mode_a_options():
    opts = ["Full Text"] + list(_SYSTEM_ALIASES_SAFE.keys())
    return opts if len(opts) > 1 else _DEFAULT_A_OPTIONS

# =================== HELPERS ===================
UNICEF_REGIONS = ["ECARO","EAPRO","ESARO","LACRO","MENARO","ROSA","WCARO","HQ","Other"]
DOC_TYPES = ["policy","communication","data/research","strategic plan","procedure","CPD","COAR","SAR","RAM3","other"]

COUNTRY_HINTS = [
    "Afghanistan","Albania","Algeria","Angola","Argentina","Armenia","Australia","Austria","Azerbaijan",
    "Bangladesh","Belarus","Belgium","Benin","Bhutan","Bolivia","Bosnia","Botswana","Brazil","Bulgaria","Burkina Faso","Burundi",
    "Cambodia","Cameroon","Canada","Central African Republic","Chad","Chile","China","Colombia","Comoros","Congo","Costa Rica","Cote d'Ivoire","Ivory Coast","Croatia","Cuba","Cyprus","Czech",
    "Denmark","Djibouti","Dominican","Dominica","Ecuador","Egypt","El Salvador","Eritrea","Estonia","Eswatini","Ethiopia",
    "Fiji","Finland","France","Gabon","Gambia","Georgia","Germany","Ghana","Greece","Guatemala","Guinea","Guinea-Bissau","Guyana",
    "Haiti","Honduras","Hungary","Iceland","India","Indonesia","Iran","Iraq","Ireland","Israel","Italy",
    "Jamaica","Japan","Jordan","Kazakhstan","Kenya","Kiribati","Kuwait","Kyrgyzstan","Laos","Latvia","Lebanon","Lesotho","Liberia","Libya","Lithuania","Luxembourg",
    "Madagascar","Malawi","Malaysia","Maldives","Mali","Malta","Mauritania","Mauritius","Mexico","Moldova","Mongolia","Montenegro","Morocco","Mozambique","Myanmar",
    "Namibia","Nepal","Netherlands","New Zealand","Nicaragua","Niger","Nigeria","North Macedonia","Norway",
    "Oman","Pakistan","Panama","Papua New Guinea","Paraguay","Peru","Philippines","Poland","Portugal",
    "Qatar","Romania","Russia","Rwanda","Samoa","Saudi Arabia","Senegal","Serbia","Sierra Leone","Singapore","Slovakia","Slovenia","Solomon Islands","Somalia","South Africa","South Sudan","Spain","Sri Lanka","Sudan","Suriname","Sweden","Switzerland","Syria",
    "Tajikistan","Tanzania","Thailand","Timor-Leste","Togo","Tonga","Tunisia","Turkey","Turkiye","Turkmenistan","Tuvalu",
    "Uganda","Ukraine","United Arab Emirates","UAE","United Kingdom","UK","England","Scotland","Wales","United States","USA","Uruguay","Uzbekistan",
    "Vanuatu","Venezuela","Viet Nam","Vietnam",
    "Yemen","Zambia","Zimbabwe","Global","Headquarters","HQ"
]
REGION_MAP = {
    "Afghanistan":"ROSA","Pakistan":"ROSA","India":"ROSA","Nepal":"ROSA","Sri Lanka":"ROSA","Bangladesh":"ROSA",
    "Albania":"ECARO","Bosnia":"ECARO","Serbia":"ECARO","Croatia":"ECARO","Montenegro":"ECARO","Moldova":"ECARO",
    "Kyrgyzstan":"ECARO","Kazakhstan":"ECARO","Tajikistan":"ECARO","Uzbekistan":"ECARO","Azerbaijan":"ECARO",
    "Georgia":"ECARO","Armenia":"ECARO","Ukraine":"ECARO","Turkey":"ECARO","Turkiye":"ECARO",
    "Somalia":"ESARO","Kenya":"ESARO","Ethiopia":"ESARO","Tanzania":"ESARO","Uganda":"ESARO","South Sudan":"ESARO",
    "Eswatini":"ESARO","Zambia":"ESARO","Zimbabwe":"ESARO","Mozambique":"ESARO","Angola":"ESARO",
    "Cameroon":"WCARO","Nigeria":"WCARO","Ghana":"WCARO","Senegal":"WCARO","Cote d'Ivoire":"WCARO","Ivory Coast":"WCARO",
    "Niger":"WCARO","Mali":"WCARO","Burkina Faso":"WCARO","Chad":"WCARO",
    "Lebanon":"MENARO","Jordan":"MENARO","Yemen":"MENARO","Syria":"MENARO","Iraq":"MENARO","Morocco":"MENARO",
    "Tunisia":"MENARO","Algeria":"MENARO","Iran":"MENARO","Egypt":"MENARO",
    "China":"EAPRO","Philippines":"EAPRO","Viet Nam":"EAPRO","Vietnam":"EAPRO","Indonesia":"EAPRO","Thailand":"EAPRO",
    "Malaysia":"EAPRO","Cambodia":"EAPRO","Laos":"EAPRO","Myanmar":"EAPRO","Mongolia":"EAPRO","Papua New Guinea":"EAPRO",
    "Fiji":"EAPRO","Samoa":"EAPRO","Solomon Islands":"EAPRO","Vanuatu":"EAPRO","Timor-Leste":"EAPRO",
    "Brazil":"LACRO","Mexico":"LACRO","Argentina":"LACRO","Chile":"LACRO","Peru":"LACRO","Colombia":"LACRO","Ecuador":"LACRO",
    "Bolivia":"LACRO","Paraguay":"LACRO","Uruguay":"LACRO","Guatemala":"LACRO","Honduras":"LACRO","El Salvador":"LACRO",
    "Nicaragua":"LACRO","Costa Rica":"LACRO","Panama":"LACRO","Dominican":"LACRO","Haiti":"LACRO",
}
REGION_TOKENS = {"ECAR":"ECARO","ECARO":"ECARO","EAP":"EAPRO","EAPRO":"EAPRO","ESA":"ESARO","ESARO":"ESARO",
                 "LAC":"LACRO","LACRO":"LACRO","MENA":"MENARO","MENARO":"MENARO","ROSA":"ROSA",
                 "WCA":"WCARO","WCARO":"WCARO","HQ":"HQ","Headquarters":"HQ","Global":"HQ"}

def detect_country_from_name(name: str) -> str:
    low = str(name or "").lower()
    for c in COUNTRY_HINTS:
        if c.lower() in low:
            return "Global/HQ" if c in {"Global","Headquarters","HQ"} else c
    if re.search(r"\b(hq|headquarters|global)\b", low): return "Global/HQ"
    return ""

def detect_country_from_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip(): return ""
    low = text.lower()
    for c in COUNTRY_HINTS:
        if c.lower() in low:
            return "Global/HQ" if c in {"Global","Headquarters","HQ"} else c
    if re.search(r"\b(hq|headquarters|global)\b", low): return "Global/HQ"
    return ""

def region_from_country(country: str) -> str:
    if not country: return ""
    if "global" in country.lower() or "hq" in country.lower(): return "HQ"
    for k,v in REGION_MAP.items():
        if k.lower() in country.lower(): return v
    return ""

def detect_region_tokens(text: str, name: str) -> str:
    target = f"{name or ''} {text or ''}".lower()
    for token, reg in REGION_TOKENS.items():
        if token.lower() in target: return reg
    return ""

def detect_year_from_name(name: str) -> str:
    m = re.findall(r"(19[5-9]\d|20[0-3]\d)", str(name))
    return max(m) if m else ""

# =================== CACHING (speed) ===================
@st.cache_data(show_spinner=False)
def _parse_bytes_cached(name: str, data: bytes):
    # Persist bytes to temp file, then call your parse_file (handles OCR if configured)
    ext = os.path.splitext(name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    parsed = parse_file(tmp_path)
    return {"doc_id": parsed.doc_id, "text": parsed.text or ""}

# =================== DIAGNOSTICS ===================
if SHOW_DIAGNOSTICS:
    with st.sidebar.expander("Diagnostics", expanded=False):
        st.caption("Environment")
        st.json({"cwd": os.getcwd()})
        try:
            st.caption("OCR")
            st.json(get_ocr_status())
        except Exception:
            st.info("OCR status not available")

# =================== UI: UPLOAD ===================
st.markdown("### 1) Upload documents")
uploaded = st.file_uploader(
    "Upload PDF/DOCX/TXT (single or multiple)",
    type=["pdf","docx","doc","txt"],
    accept_multiple_files=True
)

# NEW: auto-clear old caches when a new set of files is uploaded
_dataset_id = compute_dataset_id(uploaded_files=uploaded) if uploaded else ""
if _dataset_id and ensure_fresh_dataset(_dataset_id):
    st.toast("Detected new upload(s). Data caches refreshed.", icon="🔄")

if not uploaded:
    st.info("Upload one or more files to begin.")
    st.stop()

# Persist uploaded bytes across reruns
if "files_payload" not in st.session_state:
    st.session_state.files_payload = []

# If the current uploader contents differ from previously persisted payload, refresh it
if uploaded and (len(st.session_state.files_payload) != len(uploaded) or
                 [f.name for f in uploaded] != [p["name"] for p in st.session_state.files_payload]):
    st.session_state.files_payload = [{"name": f.name, "data": f.read()} for f in uploaded]

files_payload = st.session_state.files_payload

# Parse + initial metadata (cached)
parse_status, meta_rows = [], []
for fp in files_payload:
    parsed = _parse_bytes_cached(fp["name"], fp["data"])
    text = parsed["text"]
    parse_status.append({"doc_name": fp["name"], "chars_extracted": len(text)})

    country_guess = (simple_country_guess(text) or detect_country_from_name(fp["name"]) or detect_country_from_text(text) or "")
    region_guess  = (region_from_country(country_guess) or detect_region_tokens(text, fp["name"]) or "")
    year_guess    = (detect_year(text) or detect_year_from_name(fp["name"]) or "")

    meta_rows.append({
        "doc_name": fp["name"],
        "doc_id": parsed["doc_id"],
        "provenance": "internal",
        "doc_type": "policy",
        "country": country_guess,
        "unicef_region": region_guess,
        "year": year_guess
    })

st.markdown("#### Parse Status")
st.dataframe(pd.DataFrame(parse_status), use_container_width=True)

meta_df = pd.DataFrame(meta_rows, columns=["doc_name","doc_id","provenance","doc_type","country","unicef_region","year"])

# =================== FORM (stable submit) ===================
with st.form("normalize_form", clear_on_submit=False):
    st.markdown("### 2) Mark per-file metadata")
    edited = st.data_editor(
        meta_df,
        key="meta_editor",
        num_rows="fixed",
        column_config={
            "provenance": st.column_config.SelectboxColumn(options=["internal","external"], required=True),
            "doc_type": st.column_config.SelectboxColumn(options=DOC_TYPES, required=True),
            "unicef_region": st.column_config.SelectboxColumn(options=UNICEF_REGIONS, help="Pick 'HQ' for HQ/Global docs"),
            "country": st.column_config.TextColumn(help="Type country or 'Global/HQ' / 'Multi-country'"),
            "year": st.column_config.TextColumn(help="From text or filename; edit if needed"),
        },
        hide_index=True
    )

    st.markdown("### 3) Choose Mode")
    mode = st.radio(
        "Mode",
        ["(Auto) Findings only", "A — System headings (wide)", "B — Your headings (long)"],
        index=0,
        key="mode_radio"
    )
    selected_mode = "AUTO" if mode.startswith("(") else ("A" if mode.startswith("A") else "B")

    user_heads = {}
    if selected_mode == "B":
        st.markdown("#### Enter your headings and aliases (one per line)")
        st.caption("Format: **Canonical | alias1, alias2, alias3**  (up to 6 aliases). Example:\n"
                   "Findings | Findings, Key Findings, Results, Observations\n"
                   "Methodology | Methods, Approach, Design, Limitations")
        user_heads_text = st.text_area(
            "Headings map",
            height=140,
            key="user_heads_text",
            placeholder=(
                "Findings | Findings, Key Findings, Results, Observations\n"
                "Conclusions | Conclusion, Key Conclusions\n"
                "Recommendations | Actions, Next Steps, Way Forward"
            )
        )
        try:
            for line in user_heads_text.splitlines():
                line = line.strip()
                if not line: continue
                if "|" in line:
                    canon, aliases = [p.strip() for p in line.split("|", 1)]
                    alias_list = [a.strip() for a in aliases.split(",") if a.strip()]
                else:
                    canon, alias_list = line, []
                alias_list = [canon] + alias_list
                user_heads[canon] = alias_list[:7]
        except Exception as e:
            st.warning(f"Could not parse your headings map: {e}")
            user_heads = {}

    st.markdown("### 4) Select the analysis column for later pages")
    if selected_mode == "A":
        opts = _mode_a_options()
        default_idx = opts.index("Findings") if "Findings" in opts else 0
        analysis_pick = st.selectbox(
            "Run topics/rating on:",
            opts,
            index=default_idx,
            key="analysis_pick_mode_a"
        )
    elif selected_mode == "B":
        opts = ["Full Text"] + (list(user_heads.keys()) if user_heads else [])
        analysis_pick = st.selectbox(
            "Run topics/rating on:",
            opts if opts else ["Full Text"],
            index=0,
            key="analysis_pick_mode_b"
        )
    else:  # AUTO
        analysis_pick = st.selectbox(
            "Run topics/rating on:",
            ["Findings", "Full Text"],
            index=0,
            key="analysis_pick_mode_auto"
        )

    submitted = st.form_submit_button("Consolidate", type="primary", use_container_width=True)

# =================== ACTION ===================
if submitted:
    rows, status_msgs = [], []
    meta_records = edited.to_dict(orient="records")
    meta_lookup = {r["doc_name"]: r for r in meta_records}

    prog = st.progress(0.0, text="Consolidating…")
    total = len(files_payload)

    try:
        for i, fp in enumerate(files_payload, start=1):
            meta = meta_lookup.get(fp["name"])
            if meta is None:
                st.error(f"Metadata missing for file: {fp['name']}")
                continue

            parsed = _parse_bytes_cached(fp["name"], fp["data"])
            full_text = parsed["text"]

            country = meta.get("country") or detect_country_from_name(fp["name"]) or detect_country_from_text(full_text) or ("Global/HQ" if re.search(r"\b(hq|headquarters|global)\b", fp["name"].lower()) else "")
            region  = meta.get("unicef_region") or region_from_country(country) or detect_region_tokens(full_text, fp["name"]) or ("HQ" if "global" in str(country).lower() or "hq" in str(country).lower() else "")
            year    = meta.get("year") or detect_year(full_text) or detect_year_from_name(fp["name"]) or ""

            meta_payload = {
                "doc_id": meta["doc_id"], "doc_name": meta["doc_name"],
                "provenance": meta["provenance"], "doc_type": meta["doc_type"],
                "country": country, "unicef_region": region if region else "", "year": year,
            }

            if selected_mode == "A":
                row = build_mode_a_row(meta_payload, full_text)
                if not isinstance(row.get("full_text",""), str) or not row["full_text"].strip():
                    row["full_text"] = full_text or ""
                rows.append(row)

            elif selected_mode == "B":
                if not user_heads:
                    row = build_mode_a_row(meta_payload, full_text)
                    if not isinstance(row.get("full_text",""), str) or not row["full_text"].strip():
                        row["full_text"] = full_text or ""
                    rows.append(row)
                    status_msgs.append(f"{fp['name']}: Mode B had no headings; fell back to Mode A.")
                else:
                    out_rows = build_mode_b_rows(meta_payload, full_text, user_heads)
                    for r in out_rows:
                        if not isinstance(r.get("full_text",""), str) or not r["full_text"].strip():
                            r["full_text"] = full_text or ""
                        rows.append(r)

            else:  # AUTO
                row = build_auto_row(meta_payload, full_text)
                if not isinstance(row.get("full_text",""), str) or not row["full_text"].strip():
                    row["full_text"] = full_text or ""
                rows.append(row)

            prog.progress(i/total, text=f"Consolidating… ({i}/{total})")

    finally:
        prog.empty()

    if not rows:
        st.error("No rows produced. Please check inputs and try again.")
        st.stop()

    df = pd.DataFrame(rows)

    # =================== analysis_text ===================
    # STRICT assignment first
    if analysis_pick == "Full Text":
        df["analysis_text"] = df.get("full_text", "")
    else:
        if analysis_pick in df.columns:
            df["analysis_text"] = df[analysis_pick]
        elif {"heading","section_text"}.issubset(df.columns):
            df["analysis_text"] = df.apply(
                lambda r: r["section_text"] if str(r.get("heading","")) == analysis_pick else "",
                axis=1
            )
        else:
            df["analysis_text"] = df.get("Findings", "")

    # ---------- Mode-A soft rescue (only for the chosen heading) ----------
    def _soft_rescue_extract(txt: str, aliases: list, win_lines: int = 12) -> str:
        if not isinstance(txt, str) or not txt.strip():
            return ""
        lines = txt.splitlines()
        aliases_low = [a.lower() for a in (aliases or []) if a]
        for i, line in enumerate(lines):
            low = line.strip().lower()
            if any(a in low for a in aliases_low):
                start = max(0, i-2); end = min(len(lines), i+win_lines)
                return "\n".join(lines[start:end]).strip()
        return ""

    rescues = 0
    if selected_mode == "A" and analysis_pick not in ("Full Text",):
        blanks = df["analysis_text"].astype(str).str.strip().eq("")
        if blanks.any():
            aliases = SYSTEM_ALIASES.get(analysis_pick, [analysis_pick])
            rescued = df.loc[blanks, "full_text"].apply(lambda t: _soft_rescue_extract(t, aliases))
            non_empty = rescued.astype(str).str.strip().ne("")
            if non_empty.any():
                df.loc[blanks & non_empty, "analysis_text"] = rescued[non_empty]
                rescues = int(non_empty.sum())

    # AUTO lenient fill (or when Full Text chosen)
    if selected_mode == "AUTO" or analysis_pick == "Full Text":
        blank = df["analysis_text"].astype(str).str.strip().eq("")
        if blank.any():
            src = "Findings" if "Findings" in df.columns else "full_text"
            if src in df.columns:
                df.loc[blank, "analysis_text"] = df.loc[blank, src].astype(str).str.slice(0, 1500)

    # =================== Persist + Preview ===================
    outpath = "consolidated.csv"
    df.to_csv(outpath, index=False)
    st.session_state.consolidated_csv_path = outpath
    st.session_state.consolidated_mode = selected_mode
    st.session_state.docs_count = len(meta_records)
    st.session_state.analysis_column_name = "analysis_text"

    # Match report (helps explain why A looked empty before)
    if selected_mode in {"A","B"} and analysis_pick != "Full Text":
        if selected_mode == "A" and analysis_pick in df.columns:
            matched = df[analysis_pick].astype(str).str.strip().ne("").sum()
            msg = f"“{analysis_pick}” matched strictly in {matched} of {len(df)} row(s)."
            if rescues:
                msg += f" Soft-rescued {rescues} more."
            st.info(msg)
        elif selected_mode == "B" and {"heading","section_text"}.issubset(df.columns):
            mask = (df["heading"] == analysis_pick) & df["section_text"].astype(str).str.strip().ne("")
            matched = mask.sum()
            st.info(f"“{analysis_pick}” matched in {matched} row(s).")

    st.success(f"Consolidated {st.session_state.docs_count} document(s). Mode={st.session_state.consolidated_mode}.")
    if status_msgs:
        st.info(" • " + "\n • ".join(status_msgs))

    st.download_button(
        "Download consolidated.csv",
        data=df.to_csv(index=False),
        file_name="consolidated.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.markdown("#### Preview")
    st.dataframe(df.head(50), use_container_width=True)
