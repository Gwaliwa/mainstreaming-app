
from __future__ import annotations
from typing import Dict, List
import math, re, pandas as pd

DIMENSIONS = [
    "Child-rights integration",
    "Best interests of the child",
    "Non-discrimination & equity",
    "Meaningful child participation",
    "Accountability & redress",
    "Rights-based programming signals",
]

# simple keyword cues per dimension (fallback when no LLM)
CUES = {
    "Child-rights integration": ["child rights", "crc", "rights-based", "mainstreaming"],
    "Best interests of the child": ["best interests", "primary consideration"],
    "Non-discrimination & equity": ["equity", "non-discrimination", "disaggregation", "leave no one behind"],
    "Meaningful child participation": ["child participation", "consultation", "u-report", "adolescent participation"],
    "Accountability & redress": ["accountability", "grievance", "redress", "remedy", "psea", "safeguarding"],
    "Rights-based programming signals": ["advocacy", "hrba", "access to justice", "rule of law", "evidence", "capacity building"],
}

def score_text_0_4(text:str, cues:List[str])->int:
    t = text.lower()
    hits = sum(1 for c in cues if c in t)
    if hits >= 4: return 4
    if hits == 3: return 3
    if hits == 2: return 2
    if hits == 1: return 1
    return 0

def rate_documents(df: pd.DataFrame, analysis_col: str) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        base = {"doc_id": r.get("doc_id"), "doc_name": r.get("doc_name")}
        text = str(r.get(analysis_col) or "")
        scores = {d: score_text_0_4(text, CUES[d]) for d in DIMENSIONS}
        overall = round(sum(scores.values())/len(DIMENSIONS),2)
        base.update(scores)
        base["Overall (0-4)"]=overall
        rows.append(base)
    return pd.DataFrame(rows)
