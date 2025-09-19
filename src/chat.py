
from __future__ import annotations
import pandas as pd

def extractive_summary(df: pd.DataFrame, text_col: str, max_chars:int=1200)->str:
    # naive: take first N chars from each doc's analysis column
    parts=[]
    for _, r in df.iterrows():
        name = r.get("doc_name","")
        snippet = (str(r.get(text_col,""))[:max_chars]).strip().replace("\n"," ")
        parts.append(f"- {name}: {snippet}")
    return "\n".join(parts[:10])
