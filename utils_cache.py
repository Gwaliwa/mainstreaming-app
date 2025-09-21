import streamlit as st
import pandas as pd
from functools import lru_cache

@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file with Streamlit cache."""
    return pd.read_csv(path)

@st.cache_resource
def load_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Load sentence transformer embedder once."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)

@st.cache_resource
def build_heavy_model(builder_func):
    """Cache heavy model (e.g., BERTopic, pipelines)."""
    return builder_func()
