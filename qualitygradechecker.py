import streamlit as st
import pandas as pd
import numpy as np
import joblib
FEATURES = ['ph', 'temperature', 'taste', 'odor', 'fat', 'turbidity', 'colour']

CLASS_LABELS = {
    0: ("Low Quality", "🚨", "red"),
    1: ("Medium Quality", "⚠️", "orange"),
    2: ("High Quality", "💎", "green")
}
IMPROVEMENT_TIPS = {
    0: [
        "Improve hygiene and storage to avoid contamination.",
        "Cool the milk immediately after collection.",
        "Check pH and turbidity to detect spoilage.",
        "Use clean equipment during handling.",
        "Ensure cows receive clean feed and water."
    ],
    1: [
        "Maintain consistent refrigeration temperature.",
        "Improve fat and taste quality with better feeding.",
        "Reduce odor by cleaning storage containers regularly.",
        "Monitor pH levels more frequently.",
        "Avoid delays between milking and storage."
    ],
    2: [
        "Maintain current hygiene and handling practices.",
        "Keep storage temperature stable.",
        "Continue regular equipment cleaning.",
        "Monitor pH and fat levels regularly.",
        "Follow the same routine to maintain high quality."
    ]
}

st.set_page_config(
    page_title="Milk Quality Classifier",
    layout="wide"
)
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("Quality_model.pkl")
        scaler = joblib.load("grade_point_scaler.pkl")
        feature_order = joblib.load("Selected_features.pkl")
        return model, scaler, feature_order
    except:
        st.error("❌ Failed to load model or scaler.")
        st.stop()

model, scaler, feature_order = load_assets()

st.title("🥛 Milk Quality Prediction App (KNN Classifier)")
st.markdown("---")
with st.sidebar:
    st.header("Input Milk Test Parameters")
    st.markdown("---")

    ph = st.slider("pH Value", 0.0, 14.0, 6.5, 0.1)
    temperature = st.slider("Temperature (°C)", 0.0, 50.0, 25.0, 0.5)
    taste = st.slider("Taste Index", 0, 1, 1)
    odor = st.slider("Odor Index", 0, 1, 0)
    fat = st.slider("Fat Content (%)", 0.0, 1.0, 0.0)
    turbidity = st.slider("Turbidity", 0.0, 1.0, 1.0, 0.1)
    colour = st.number_input("Colour Index", min_value=0, max_value=255, value=0, step=1)
if st.button("🔍 Predict Milk Quality"):
    input_data = pd.DataFrame([[ph, temperature, taste, odor, fat, turbidity, colour]], columns=FEATURES)

    input_data = input_data.reindex(columns=feature_order)
    scaled = scaler.transform(input_data)

    pred = int(model.predict(scaled)[0])
    quality_label, icon, color = CLASS_LABELS[pred]

    st.markdown("## 🧪 Prediction Result")
    st.markdown("---")
    st.markdown(f"""
        <div style="
            text-align:center;
            background-color:white;
            padding:25px;
            border-radius:12px;
            border-bottom:6px solid {color};
            box-shadow:0 4px 8px rgba(0,0,0,0.1);
        ">
            <h2 style="color:{color};">{quality_label} {icon}</h2>
        </div>
    """, unsafe_allow_html=True)

    st.success(f"Predicted Quality Code: **{pred}**")
    st.markdown("---")
    st.markdown("### 🛠 Simple Tips to Improve Milk Quality")

    for tip in IMPROVEMENT_TIPS[pred]:
        st.markdown(f"- ✔️ {tip}")
