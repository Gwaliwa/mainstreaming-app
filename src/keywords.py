
from __future__ import annotations
import pandas as pd
import re
from collections import Counter

def exact_counts(df: pd.DataFrame, text_col: str, keywords: list[str]) -> pd.DataFrame:
    rows=[]
    for _, r in df.iterrows():
        text = str(r[text_col]).lower()
        counts = {k: text.count(k.lower()) for k in keywords}
        rows.append({"doc_id": r["doc_id"], "doc_name": r["doc_name"], **counts})
    return pd.DataFrame(rows)

def semantic_counts(df: pd.DataFrame, text_col: str, keywords: list[str]) -> pd.DataFrame:
    # simple proxy: count occurrences of substrings that contain keyword or its plural/stem
    rows=[]
    for _, r in df.iterrows():
        text = str(r[text_col]).lower()
        counts = {}
        for k in keywords:
            stem = re.sub(r"(ing|ed|s)$","",k.lower())
            counts[k] = len(re.findall(rf"\b{re.escape(stem)}\w*\b", text))
        rows.append({"doc_id": r["doc_id"], "doc_name": r["doc_name"], **counts})
    return pd.DataFrame(rows)
