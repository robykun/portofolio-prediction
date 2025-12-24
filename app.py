import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import joblib

# =========================
# Load model & encoder
# =========================
@st.cache_resource
def load_model_and_encoder():
    model = joblib.load("model/titanic_model.pkl")
    encoder = joblib.load("model/sex_encoder.pkl")
    return model, encoder

model, le_sex = load_model_and_encoder()

# =========================
# Load data (untuk visualisasi)
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv(
        "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    )
    df = df[["Survived", "Pclass", "Sex", "Age", "Fare", "SibSp"]].dropna()
    return df

df = load_data()

# =========================
# UI
# =========================
st.title("🚢 Titanic Survival Prediction App")

st.sidebar.header("🧾 Data Penumpang")

pclass = st.sidebar.selectbox("Kelas Tiket", [1, 2, 3])
sex = st.sidebar.radio("Jenis Kelamin", ["Laki-laki", "Perempuan"])
age = st.sidebar.slider("Usia", 0, 80, 30)
fare = st.sidebar.slider("Harga Tiket (Fare)", 0.0, 600.0, 50.0)
sibsp = st.sidebar.slider("Jumlah Saudara/Suami/Istri", 0, 5, 0)

# Mapping UI → dataset
sex_map = {
    "Laki-laki": "male",
    "Perempuan": "female"
}

sex_encoded = le_sex.transform([sex_map[sex]])[0]

features = np.array([[pclass, sex_encoded, age, fare, sibsp]])

# =========================
# Prediction
# =========================
prediction = model.predict(features)[0]
proba = model.predict_proba(features)[0][1]

st.subheader("🎯 Hasil Prediksi")
if prediction == 1:
    st.success("Penumpang kemungkinan **🟢 Selamat**")
else:
    st.error("Penumpang kemungkinan **🔴 Tidak Selamat**")

st.metric("Probabilitas Selamat", f"{proba:.2%}")

# =========================
# Visualisasi
# =========================
st.subheader("📊 Distribusi Umur Penumpang Titanic")

df_vis = df.copy()
df_vis["SurvivedLabel"] = df_vis["Survived"].map({0: "Tidak Selamat", 1: "Selamat"})

fig_age = px.histogram(
    df_vis,
    x="Age",
    color="SurvivedLabel",
    nbins=30,
    title="Distribusi Umur vs Keselamatan"
)
st.plotly_chart(fig_age)

st.subheader("📊 Survival Rate Berdasarkan Kelas Tiket")

fig_survival = px.histogram(
    df_vis,
    x="Pclass",
    color="SurvivedLabel",
    barmode="group",
    category_orders={"Pclass": [1, 2, 3]}
)
st.plotly_chart(fig_survival)
