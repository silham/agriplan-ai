"""AgriPlan AI - Streamlit entry point (deployment smoke-test version)."""
import streamlit as st

st.set_page_config(page_title="AgriPlan AI", page_icon="🌱", layout="wide")
st.title("AgriPlan AI")
st.caption("Harvest-time price forecasts and crop recommendations for Sri Lankan vegetable farmers.")

try:
    import catboost
    import pandas as pd
    import sklearn

    st.success(f"Environment OK: catboost {catboost.__version__}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}")
except Exception as exc:  # pragma: no cover
    st.error(f"Environment problem: {exc}")

st.info("The full application is under construction.")
