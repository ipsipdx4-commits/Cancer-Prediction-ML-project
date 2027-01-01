import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE = Path(__file__).parent

st.set_page_config(page_title="Cancer Risk Level Predictor")

@st.cache_resource
def load_files():
    model, le = joblib.load(BASE / "risk_model.pkl")
    info = joblib.load(BASE / "feature_info.pkl")
    return model, le, info

model, le, info = load_files()

st.title("Cancer Risk Level Predictor")
st.caption("Learning project. Not for medical diagnosis.")

values = {}
cols = st.columns(2)

for i, (name, r) in enumerate(info.items()):
    lo, hi, med = float(r["min"]), float(r["max"]), float(r["median"])
    with cols[i % 2]:
        if lo == hi:
            values[name] = lo
            st.write(f"{name}: {lo} (fixed)")
        elif lo.is_integer() and hi.is_integer():
            values[name] = st.slider(name, int(lo), int(hi), int(med))
        else:
            values[name] = st.number_input(name, lo, hi, med)

if st.button("Predict"):
    input_df = pd.DataFrame([values])[list(info.keys())]
    pred = model.predict(input_df)[0]
    probs = model.predict_proba(input_df)[0]

    label = le.inverse_transform([pred])[0]
    st.subheader(f"Predicted risk level: {label}")

    st.bar_chart(pd.DataFrame({"Probability": probs}, index=le.classes_))