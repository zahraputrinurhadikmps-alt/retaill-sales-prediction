import streamlit as st
import pandas as pd
import joblib

# ==========================
# LOAD MODEL
# ==========================
pipeline = joblib.load("model_pembelian.pkl")

# ==========================
# KONFIGURASI HALAMAN
# ==========================
st.set_page_config(
    page_title="Retail Sales Prediction",
    page_icon="🛒",
    layout="centered"
)

st.title("🛒 Retail Sales Prediction")
st.write("Masukkan data transaksi untuk memprediksi **Total Sale**.")

st.divider()

# ==========================
# INPUT USER
# ==========================

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=25
)

category = st.selectbox(
    "Category",
    ["Beauty", "Clothing", "Electronics"]
)

quantiy = st.number_input(
    "Quantity",
    min_value=1,
    value=1
)

cogs = st.number_input(
    "COGS",
    min_value=0.0,
    value=50.0
)

month = st.selectbox(
    "Month",
    list(range(1,13))
)

hour = st.selectbox(
    "Hour",
    list(range(0,24))
)

st.divider()

# ==========================
# PREDIKSI
# ==========================

if st.button("Prediksi Total Sale"):

    input_data = pd.DataFrame({
        "gender":[gender],
        "age":[age],
        "category":[category],
        "quantiy":[quantiy],
        "cogs":[cogs],
        "month":[month],
        "hour":[hour]
    })

    hasil = pipeline.predict(input_data)

    st.success("Prediksi berhasil")

    st.metric(
        label="Prediksi Total Sale",
        value=f"Rp {hasil[0]:,.2f}"
    )

    st.write("### Data Input")

    st.dataframe(input_data)