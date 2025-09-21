PATCH NOTES – Navigation & Caching Fixes
=======================================

1) **Navigation Fix**
   - Replace any markdown links/buttons like `](/Rating)` or `open_url("/Summary")`
     with Streamlit-native links:

       st.page_link("pages/2_📊_Rating.py", label="Rating", icon=":bar_chart:")

   - See `sidebar_nav_snippet.py.txt` for a ready block to paste into app.py.

2) **Caching Fix**
   - Import helpers from utils_cache.py to stop reloading CSVs and ML models:

       from utils_cache import load_csv, load_embedder, build_heavy_model

   - Example:

       df = load_csv("consolidated.csv")
       embedder = load_embedder()

3) **Render Health Fix**
   - The .streamlit/config.toml included is Render-friendly.
   - Keeps health checks green, disables telemetry, and applies UNICEF color style.

4) **Regex to find legacy links**
   Search: \]\(/[^)]+\)
   Replace: use st.page_link() with correct page reference.

After these patches, navigation works across pages, and heavy models don’t reload.
