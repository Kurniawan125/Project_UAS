import joblib
import os

# 1. Simpan pipeline terbaik beserta metadata threshold optimal
artifact = {
    "model_name": best_model_name,
    "pipeline": fitted_pipes[best_model_name],
    "threshold": float(opt_row["threshold"]) if "opt_row" in globals() else 0.5,
    "feature_columns": list(X_train.columns),
}

model_artifact_path = os.path.join(OUT_DIR, "fraud_model_artifact.joblib")
joblib.dump(artifact, model_artifact_path)
print("Artefak model tersimpan di:", model_artifact_path)

# 2. Tulis skrip aplikasi Streamlit lengkap (streamlit_app.py) tanpa menggunakan magic commands
streamlit_code = f'''import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Deteksi Penipuan Kartu Kredit",
    page_icon="💳",
    layout="centered"
)

# Judul Utama Aplikasi
st.title("💳 Sistem Deteksi Fraud Kartu Kredit")
st.write("""
Aplikasi ini mensimulasikan deployment model Machine Learning untuk mendeteksi transaksi kartu kredit yang mencurigakan (Fraud).
Sistem menggunakan model terbaik yang telah dilatih dengan optimasi threshold berbasis biaya (*cost-sensitive threshold*).
""")

# Menentukan lokasi file artefak secara dinamis
ARTIFACT_PATH = "{model_artifact_path}"
if not os.path.exists(ARTIFACT_PATH):
    # Jika dijalankan di luar Colab (lokal), coba cek direktori saat ini
    ARTIFACT_PATH = "fraud_model_artifact.joblib"

@st.cache_resource
def load_model_artifact(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None

artifact = load_model_artifact(ARTIFACT_PATH)

if artifact is None:
    st.error(f"File artefak model (`{{ARTIFACT_PATH}}`) tidak ditemukan! Sila jalankan pelatihan model terlebih dahulu di Colab untuk menyimpan model.")
else:
    # Ekstrak komponen dari artefak
    model_name = artifact.get("model_name", "LightGBM")
    pipe = artifact["pipeline"]
    threshold = artifact.get("threshold", 0.06)
    feature_cols = artifact["feature_columns"]

    # Menampilkan informasi model aktif
    st.sidebar.markdown("### 🛠️ Informasi Model")
    st.sidebar.info(f"**Model Aktif:** {{model_name}}\n\n**Ambang Batas (Threshold):** {{threshold:.2f}}")
    st.sidebar.markdown("""
    *Threshold disesuaikan berdasarkan analisis biaya finansial (menekan False Negative dengan biaya Rp100 vs False Positive Rp5).* 
    """)

    st.subheader("📥 Input Data Transaksi")
    st.write("Masukkan detail informasi transaksi di bawah ini untuk melakukan verifikasi risiko:")

    # Kita buat default value menggunakan nilai median dari dataset (atau nilai netral jika tidak ada)
    col1, col2 = st.columns(2)

    with col1:
        time_val = st.number_input("Waktu Transaksi (Detik dari baseline)", min_value=0.0, value=80000.0, step=100.0)
        v14_val = st.number_input("Fitur PCA V14 (Sangat Sensitif)", value=-0.4, step=0.1)
        v12_val = st.number_input("Fitur PCA V12", value=-0.2, step=0.1)

    with col2:
        amount_val = st.number_input("Jumlah Transaksi (Amount dalam USD/Rupiah)", min_value=0.0, value=85.0, step=5.0)
        v17_val = st.number_input("Fitur PCA V17", value=-0.1, step=0.1)
        v10_val = st.number_input("Fitur PCA V10", value=-0.1, step=0.1)

    # Fitur PCA lainnya yang tidak di-input manual diisi dengan default 0.0
    if st.button("🔍 Analisis Risiko Transaksi", use_container_width=True):
        # Buat dictionary data
        input_data = {{col: 0.0 for col in feature_cols}}
        input_data["Time"] = time_val
        input_data["Amount"] = amount_val
        input_data["V14"] = v14_val
        input_data["V12"] = v12_val
        input_data["V17"] = v17_val
        input_data["V10"] = v10_val

        # Konversi ke DataFrame
        input_df = pd.DataFrame([input_data])

        # Prediksi Probabilitas
        proba = float(pipe.predict_proba(input_df)[:, 1][0])
        is_fraud = proba >= threshold

        # Menampilkan Hasil
        st.subheader("📊 Hasil Evaluasi Sistem")
        
        # Kolom metrik
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric("Probabilitas Indikasi Fraud", f"{{proba:.2%}}")
        with m_col2:
            st.metric("Ambang Batas Keputusan", f"{{threshold:.2%}}")

        if is_fraud:
            st.error("⚠️ **STATUS: TRANSAKSI BERISIKO FRAUD / PENIPUAN**")
            st.markdown(f"""
            **Rekomendasi Tindakan:**
            - Transaksi ditahan sementara waktu.
            - Segera lakukan verifikasi manual atau hubungi pemilik kartu kredit.
            """)
        else:
            st.success("✅ **STATUS: TRANSAKSI AMAN (NORMAL)**")
            st.markdown("""
            **Rekomendasi Tindakan:**
            - Transaksi dapat langsung diproses tanpa hambatan.
            """)
'''

# Gunakan penulisan file Python standar agar tidak terjadi SyntaxError di script lokal
app_path = "/mount/src/project_uas/streamlit_app.py"
os.makedirs(os.path.dirname(app_path), exist_ok=True)
with open(app_path, "w", encoding="utf-8") as f:
    f.write(streamlit_code)

print("Skrip Streamlit yang valid tersimpan di:", app_path)
