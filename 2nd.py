import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="AI Breast Cancer Predictor",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------

st.markdown("""
<style>

.main{
    background:#f8fafc;
}

.metric-card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 5px 15px rgba(0,0,0,.1);
}

.big-font{
    font-size:40px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD DATA
# -----------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=.2,
    random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# -----------------------------
# HEADER
# -----------------------------

st.title("🩺 AI Breast Cancer Prediction System")

st.write(
"""
This application predicts whether a tumour is **Benign** or **Malignant**
using a Random Forest Machine Learning model.
"""
)

# -----------------------------
# KPI
# -----------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", f"{accuracy:.2%}")

with col2:
    st.metric("Features", len(data.feature_names))

with col3:
    st.metric("Dataset Size", len(X))

st.divider()

# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.header("Patient Measurements")

inputs = []

for feature in data.feature_names:
    value = st.sidebar.slider(
        feature,
        float(X[feature].min()),
        float(X[feature].max()),
        float(X[feature].mean())
    )
    inputs.append(value)

# -----------------------------
# PREDICTION
# -----------------------------

if st.sidebar.button("Predict"):

    prediction = model.predict([inputs])[0]

    probability = model.predict_proba([inputs])[0]

    if prediction == 1:
        st.success("✅ Prediction : BENIGN")
    else:
        st.error("⚠️ Prediction : MALIGNANT")

    st.subheader("Prediction Confidence")

    df = pd.DataFrame({
        "Class": ["Malignant", "Benign"],
        "Probability": [
            probability[0] * 100,
            probability[1] * 100
        ]
    })

    fig = px.bar(
        df,
        x="Class",
        y="Probability",
        color="Class",
        text="Probability",
        height=450
    )

    fig.update_traces(texttemplate="%{text:.2f}%")

    st.plotly_chart(fig, use_container_width=True)

    st.progress(float(max(probability)))

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------

st.divider()

st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(10)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    color="Importance",
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# DATASET PREVIEW
# -----------------------------

st.divider()

st.subheader("Dataset Preview")

st.dataframe(X.head())

st.caption("Built using Streamlit + Scikit-Learn + Plotly")
