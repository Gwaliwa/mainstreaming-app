# utils/session_data_guard.py
from __future__ import annotations
import hashlib
from pathlib import Path
import streamlit as st

DATASET_KEY = "__dataset_id__"

def _hash_path(path: str) -> str:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    try:
        size = p.stat().st_size
        mtime = int(p.stat().st_mtime)
        h = hashlib.md5()
        with p.open("rb") as f:
            head = f.read(1_000_000)
            h.update(head)
            if size > 1_000_000:
                f.seek(max(0, size - 1_000_000))
                h.update(f.read(1_000_000))
        return f"file::{p.resolve()}::{size}::{mtime}::{h.hexdigest()}"
    except Exception:
        # fallback: still changes on replace/mtime
        try:
            return f"file::{p.resolve()}::{p.stat().st_size}::{int(p.stat().st_mtime)}"
        except Exception:
            return f"file::{p}"

def _hash_uploads(uploaded_files) -> str:
    if not uploaded_files:
        return ""
    parts = []
    for uf in uploaded_files:
        try:
            buf = uf.getvalue()
        except Exception:
            buf = b""
        parts.append(f"{uf.name}:{len(buf)}:{hashlib.md5(buf).hexdigest()}")
    joined = "|".join(sorted(parts))
    return f"uploads::{hashlib.md5(joined.encode()).hexdigest()}"

def compute_dataset_id(*, consolidated_path: str | None = None, uploaded_files=None) -> str:
    if uploaded_files:
        return _hash_uploads(uploaded_files)
    if consolidated_path:
        return _hash_path(consolidated_path)
    return ""

def ensure_fresh_dataset(dataset_id: str) -> bool:
    """If dataset_id changes: clear cache_data only (keep session + cache_resource)."""
    if not dataset_id:
        return False
    prev = st.session_state.get(DATASET_KEY)
    if prev == dataset_id:
        return False
    try:
        st.cache_data.clear()  # clear all data products from previous dataset
    except Exception:
        pass
    st.session_state[DATASET_KEY] = dataset_id
    return True
