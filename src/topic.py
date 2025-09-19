
from __future__ import annotations
import pandas as pd
from typing import Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

POS_WORDS = set("good effective equitable inclusive strong robust efficient sustainable improved meaningful accountable".split())
NEG_WORDS = set("poor ineffective inequitable exclusive weak inefficient unsustainable reduced limited harmful".split())

def topic_model(df: pd.DataFrame, text_col: str, k: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    texts = df[text_col].fillna("").astype(str).tolist()
    if len(texts)==0:
        return pd.DataFrame(), pd.DataFrame()
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=1)
    X = vec.fit_transform(texts)
    k = max(2, min(k, max(2, len(texts))))  # bounds
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    # top terms per cluster
    terms = vec.get_feature_names_out()
    centroids = km.cluster_centers_
    topic_terms = []
    for i in range(k):
        top_idx = centroids[i].argsort()[-10:][::-1]
        topic_terms.append(", ".join(terms[j] for j in top_idx))
    topics_df = pd.DataFrame({"topic": list(range(k)), "top_terms": topic_terms})
    docs_df = pd.DataFrame({"doc_id": df["doc_id"], "doc_name": df["doc_name"], "topic": labels})
    return topics_df, docs_df

def simple_sentiment(text: str) -> float:
    t = text.lower()
    score = sum(1 for w in POS_WORDS if w in t) - sum(1 for w in NEG_WORDS if w in t)
    return float(score)

def sentiment_by_doc(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    out = []
    for _, r in df.iterrows():
        out.append({"doc_id": r["doc_id"], "doc_name": r["doc_name"], "sentiment": simple_sentiment(str(r[text_col]))})
    return pd.DataFrame(out)
