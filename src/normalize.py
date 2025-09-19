# src/normalize.py
# Robust, strict section extraction for Modes A/B; lenient for AUTO.

import re

# ---------------- Canonicals & Aliases ----------------
CANONICALS = [
    "Executive Summary",
    "Background / Context",
    "Objectives & Scope",
    "Methodology",
    "Findings",
    "Analysis / Discussion",
    "Conclusions",
    "Recommendations / Actions",
    "Partnerships",
]

# NOTE: Removed the overly-broad alias "Summary" to avoid false matches.
SYSTEM_ALIASES = {
    "Executive Summary": [
        "Executive Summary", "Overview", "Key Messages", "Highlights"
    ],
    "Background / Context": [
        "Background / Context", "Background", "Context", "Situation", "Rationale",
        "Update on the Context"
    ],
    "Objectives & Scope": [
        "Objectives & Scope", "Objectives", "Purpose", "Scope",
        "Evaluation Questions", "ToR Focus"
    ],
    "Methodology": [
        "Methodology", "Methods", "Approach", "Design", "Limitations"
    ],
    "Findings": [
        "Findings", "Key Findings", "Results", "Observations", "Evidence", "Insights",
        "Major Achievements and UNICEF's Contribution",
        "Major Achievements and UNICEF’s Contribution",
        "Status of child rights referencing impact and outcome indicators",
        "Every child survives and thrives",
        "Every child learns",
        "Every child is protected from violence and exploitation",
        "Every child has an equitable chance in life",
        "Every child lives in a safe and clean environment",
    ],
    "Analysis / Discussion": [
        "Analysis / Discussion", "Analysis", "Discussion", "Interpretation", "Synthesis"
    ],
    "Conclusions": [
        "Conclusions", "Conclusion", "Key Conclusions",
        "Challenges, Lessons Learned and Future Outlook",
    ],
    "Recommendations / Actions": [
        "Recommendations / Actions", "Recommendations", "Actions",
        "Way Forward", "Next Steps", "Follow-up",
        "Challenges, Lessons Learned and Future Outlook",
    ],
    "Partnerships": [
        "Partnerships", "Partnerships and Collaboration", "Stakeholders"
    ],
}

__all__ = [
    "CANONICALS",
    "SYSTEM_ALIASES",
    "build_mode_a_row",
    "build_mode_b_rows",
    "build_auto_row",
]

# ---------------- Small utils ----------------
_WS = re.compile(r"[ \t]+")
def _clean(s):
    try:
        if not isinstance(s, str): return ""
        s = s.replace("\r", "")
        s = _WS.sub(" ", s)
        s = re.sub(r"[ \t]+\n", "\n", s)
        return s.strip()
    except Exception:
        return ""

def _lines(s):
    s = _clean(s)
    return s.splitlines() if s else []

# Compile a set of **line-anchored** regexes for each alias.
# Matches:
#   - "2. Findings", "(1) Findings", "IV. Findings"
#   - "Findings:", "Findings —", "Findings -"
#   - small suffix like "Findings and analysis" (<= +12 chars)
def _alias_patterns(alias):
    a = re.escape(alias.strip())
    # allow small trailing text up to 12 chars (letters/spaces)
    small_tail = r"(?:[ \t]{1,2}[A-Za-z].{0,10})?"
    return [
        re.compile(rf"^\s*(?:[\u2022\-\–—•]\s*)?(?:\(?\d+[\.\)]\s*|[ivxlcdm]+\.\s*|\d+\s*[-–—]\s*)?{a}\s*(?::|-|–|—)?\s*{small_tail}$", re.IGNORECASE),
        re.compile(rf"^\s*{a}\s*(?::|-|–|—)?\s*{small_tail}$", re.IGNORECASE),
    ]

def _find_heading_positions(text, aliases_map):
    L = _lines(text)
    hits = []
    try:
        for i, raw in enumerate(L):
            line = raw.strip()
            if not line:
                continue
            for canon, aliases in aliases_map.items():
                for alias in aliases:
                    for pat in _alias_patterns(alias):
                        if pat.match(line):
                            hits.append((i, canon))
                            break
                    else:
                        continue
                    break
    except Exception:
        pass
    # sort & dedupe
    out, seen = [], set()
    for idx, canon in sorted(hits, key=lambda x: x[0]):
        key = (idx, canon)
        if key not in seen:
            out.append((idx, canon))
            seen.add(key)
    return out

def _segment_by_headings(text, aliases_map):
    """Hard segmentation between detected headings. Strict—no fake fills."""
    text = _clean(text)
    L = _lines(text)
    if not L: return {}
    pos = _find_heading_positions(text, aliases_map)
    if not pos: return {}
    pos.append((len(L), "__END__"))
    sections = {}
    try:
        for j in range(len(pos) - 1):
            start_idx, canon = pos[j]
            end_idx, _ = pos[j + 1]
            # everything AFTER the heading line until next heading
            chunk = _clean("\n".join(L[start_idx + 1:end_idx]))
            if chunk:
                sections.setdefault(canon, []).append(chunk)
    except Exception:
        pass
    return {k: _clean("\n\n".join(v)) for k, v in sections.items()}

def _window_around_alias_strict(text, aliases, win_lines=12):
    """Return window ONLY if an alias line exists (strict, line-anchored)."""
    text = _clean(text)
    if not text: return ""
    L = _lines(text)
    try:
        for i, raw in enumerate(L):
            line = raw.strip()
            for alias in (aliases or []):
                for pat in _alias_patterns(alias):
                    if pat.match(line):
                        start = max(0, i - 2)
                        end = min(len(L), i + win_lines)
                        return _clean("\n".join(L[start:end]))
    except Exception:
        pass
    return ""

def _ensure_non_empty_sections_strict(sections, full_text, aliases_map):
    """Fill only with real matches; no first-page fallbacks."""
    out = {}
    for canon in CANONICALS:
        cur = _clean(sections.get(canon, "")) if sections else ""
        if cur:
            out[canon] = cur
        else:
            out[canon] = _window_around_alias_strict(full_text, aliases_map.get(canon, [canon]))
    return out

# ---------------- Builders ----------------
def build_mode_a_row(meta, full_text):
    """
    Mode A (wide): STRICT — only real matches fill columns.
    Returns one row with canonical columns possibly blank if not found.
    """
    try:
        ft = _clean(full_text)
        segmented = _segment_by_headings(ft, SYSTEM_ALIASES)
        ensured = _ensure_non_empty_sections_strict(segmented, ft, SYSTEM_ALIASES)

        row = {
            "doc_id": meta.get("doc_id", ""),
            "doc_name": meta.get("doc_name", ""),
            "provenance": meta.get("provenance", ""),
            "doc_type": meta.get("doc_type", ""),
            "country": meta.get("country", ""),
            "unicef_region": meta.get("unicef_region", ""),
            "year": meta.get("year", ""),
            "full_text": ft,
            "mode": "A",
        }
        for canon in CANONICALS:
            row[canon] = ensured.get(canon, "")

        # Keep Findings persistent (but still strict, no top-of-doc fallback)
        if not row.get("Findings", "").strip():
            row["Findings"] = _window_around_alias_strict(ft, SYSTEM_ALIASES.get("Findings", ["Findings", "Results"]))

        return row
    except Exception:
        # Never crash consolidation
        return {
            "doc_id": meta.get("doc_id", ""),
            "doc_name": meta.get("doc_name", ""),
            "provenance": meta.get("provenance", ""),
            "doc_type": meta.get("doc_type", ""),
            "country": meta.get("country", ""),
            "unicef_region": meta.get("unicef_region", ""),
            "year": meta.get("year", ""),
            "full_text": _clean(full_text),
            "mode": "A",
            **{c: "" for c in CANONICALS},
        }

def build_mode_b_rows(meta, full_text, user_heads):
    """
    Mode B (long): one row per user canonical. STRICT — only real matches.
    section_text may be blank when no match is found (by design).
    """
    try:
        ft = _clean(full_text)
        # normalize user map (canonical must be included in its alias list)
        user_map = {}
        for canon, aliases in (user_heads or {}).items():
            canon = _clean(str(canon))
            if not canon: continue
            alias_list = [canon] + [ _clean(a) for a in (aliases or []) if _clean(a) ]
            # de-dupe while preserving order
            seen = set(); uniq = []
            for a in alias_list:
                a_norm = a.lower()
                if a_norm not in seen:
                    uniq.append(a); seen.add(a_norm)
            user_map[canon] = uniq

        if not user_map:
            # fallback: behave like strict Mode A canonicals but as long rows
            user_map = {k: [k] + v for k, v in SYSTEM_ALIASES.items()}

        segmented = _segment_by_headings(ft, user_map)
        rows = []
        for canon in user_map.keys():
            content = _clean(segmented.get(canon, ""))
            if not content:
                content = _window_around_alias_strict(ft, user_map.get(canon, [canon]))

            rows.append({
                "doc_id": meta.get("doc_id", ""),
                "doc_name": meta.get("doc_name", ""),
                "provenance": meta.get("provenance", ""),
                "doc_type": meta.get("doc_type", ""),
                "country": meta.get("country", ""),
                "unicef_region": meta.get("unicef_region", ""),
                "year": meta.get("year", ""),
                "heading": canon,
                "section_text": content,
                "full_text": ft,
                "mode": "B",
            })
        return rows
    except Exception:
        # Never crash consolidation
        return [{
            "doc_id": meta.get("doc_id", ""),
            "doc_name": meta.get("doc_name", ""),
            "provenance": meta.get("provenance", ""),
            "doc_type": meta.get("doc_type", ""),
            "country": meta.get("country", ""),
            "unicef_region": meta.get("unicef_region", ""),
            "year": meta.get("year", ""),
            "heading": "",
            "section_text": "",
            "full_text": _clean(full_text),
            "mode": "B",
        }]

def build_auto_row(meta, full_text):
    """
    Mode AUTO: Findings-first, then lenient fallback (short excerpt)
    so quick runs still show content when headings are messy.
    """
    try:
        ft = _clean(full_text)
        seg = _segment_by_headings(ft, SYSTEM_ALIASES)
        findings = _clean(seg.get("Findings", ""))
        if not findings:
            findings = _window_around_alias_strict(ft, SYSTEM_ALIASES.get("Findings", ["Findings", "Results"]))
        if not findings and ft:
            findings = ft[:1500]

        return {
            "doc_id": meta.get("doc_id", ""),
            "doc_name": meta.get("doc_name", ""),
            "provenance": meta.get("provenance", ""),
            "doc_type": meta.get("doc_type", ""),
            "country": meta.get("country", ""),
            "unicef_region": meta.get("unicef_region", ""),
            "year": meta.get("year", ""),
            "full_text": ft,
            "Findings": findings,
            "evaluation_section": findings,
            "mode": "AUTO",
        }
    except Exception:
        return {
            "doc_id": meta.get("doc_id", ""),
            "doc_name": meta.get("doc_name", ""),
            "provenance": meta.get("provenance", ""),
            "doc_type": meta.get("doc_type", ""),
            "country": meta.get("country", ""),
            "unicef_region": meta.get("unicef_region", ""),
            "year": meta.get("year", ""),
            "full_text": _clean(full_text),
            "Findings": "",
            "evaluation_section": "",
            "mode": "AUTO",
        }
