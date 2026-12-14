
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Deteksi Fraud Kartu Kredit",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Sistem Deteksi Dini Transaksi Fraud Kartu Kredit")

st.write("""
Aplikasi ini digunakan untuk mendeteksi transaksi kartu kredit
yang berpotensi mengalami fraud atau penipuan menggunakan
model Machine Learning.

Sistem menggunakan model terbaik yang telah dilatih
dengan optimasi threshold berbasis biaya (Cost-Sensitive Threshold).
""")

# ==========================================
# 2. MENENTUKAN LOKASI MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

possible_paths = [
    Path(os.getenv("FRAUD_MODEL_PATH", "")) if os.getenv("FRAUD_MODEL_PATH") else None,
    BASE_DIR / "fraud_model_artifact.joblib",
    BASE_DIR / "outputs" / "fraud_model_artifact.joblib",
    Path("/content/outputs/fraud_model_artifact.joblib")
]

ARTIFACT_PATH = next(
    (p for p in possible_paths if p is not None and p.is_file()),
    None
)

# ==========================================
# 3. MEMUAT MODEL MACHINE LEARNING
# ==========================================

@st.cache_resource
def load_model_artifact(path):
    return joblib.load(path)

if ARTIFACT_PATH is None:

    st.error(
        "File model fraud_model_artifact.joblib tidak ditemukan."
    )

    st.warning("""
    Pastikan file artefak model sudah tersedia di repository GitHub
    dan berada satu folder dengan streamlit_app.py,
    atau sesuaikan lokasi file model.
    """)

    st.stop()

try:
    artifact = load_model_artifact(str(ARTIFACT_PATH))

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# ==========================================
# 4. EKSTRAK KOMPONEN MODEL
# ==========================================

try:
    model_name = artifact.get("model_name", "Machine Learning")
    pipe = artifact["pipeline"]
    threshold = float(artifact.get("threshold", 0.06))
    feature_cols = list(artifact["feature_columns"])

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold harus berada antara 0 dan 1.")

    if not hasattr(pipe, "predict_proba"):
        raise ValueError("Pipeline tidak mendukung predict_proba.")

except (KeyError, TypeError, ValueError) as e:
    st.error(f"Struktur artefak model tidak valid: {e}")
    st.stop()

# ==========================================
# 5. INFORMASI MODEL
# ==========================================

st.sidebar.markdown("## ⚙️ Pengaturan Keputusan")

st.sidebar.success(f"""
**Model Aktif:** {model_name}

**Threshold Aktif:** {threshold:.2f}
""")

st.sidebar.info("""
Threshold digunakan sebagai batas keputusan
untuk menentukan apakah transaksi terindikasi fraud.
""")

st.sidebar.markdown("---")

st.sidebar.markdown("### Informasi Sistem")

st.sidebar.write("**Metode:** Machine Learning")

st.sidebar.write("**Prediksi:** Fraud / Normal")

st.sidebar.write("**Fitur:** Time, Amount, V1–V28")

# ==========================================
# 6. INPUT DATA TRANSAKSI
# ==========================================

st.header("📥 Input Data Transaksi")

st.write("""
Masukkan karakteristik transaksi kartu kredit
untuk melakukan analisis risiko fraud.
""")

col1, col2 = st.columns(2)

with col1:

    time_val = st.number_input(
        "Waktu Transaksi (Time)",
        min_value=0.0,
        value=80000.0,
        step=100.0
    )

    v14_val = st.number_input(
        "Fitur PCA V14",
        value=-0.4,
        step=0.1
    )

    v12_val = st.number_input(
        "Fitur PCA V12",
        value=-0.2,
        step=0.1
    )

with col2:

    amount_val = st.number_input(
        "Jumlah Transaksi (Amount)",
        min_value=0.0,
        value=85.0,
        step=5.0
    )

    v17_val = st.number_input(
        "Fitur PCA V17",
        value=-0.1,
        step=0.1
    )

    v10_val = st.number_input(
        "Fitur PCA V10",
        value=-0.1,
        step=0.1
    )

# ==========================================
# 7. VALIDASI FITUR MODEL
# ==========================================

required_inputs = [
    "Time", "Amount", "V14", "V12", "V17", "V10"
]

missing_features = [
    col for col in required_inputs
    if col not in feature_cols
]

if missing_features:
    st.error(
        f"Fitur berikut tidak ditemukan dalam model: {missing_features}"
    )
    st.stop()

# ==========================================
# 8. PROSES PREDIKSI
# ==========================================

if st.button(
    "🔍 Analisis Risiko Transaksi",
    use_container_width=True
):

    try:

        # Membuat data berdasarkan fitur pelatihan
        input_data = {
            col: 0.0 for col in feature_cols
        }

        input_data.update({
            "Time": time_val,
            "Amount": amount_val,
            "V14": v14_val,
            "V12": v12_val,
            "V17": v17_val,
            "V10": v10_val
        })

        # Menyesuaikan urutan kolom dengan model
        input_df = pd.DataFrame(
            [[input_data[col] for col in feature_cols]],
            columns=feature_cols
        )

        # Melakukan prediksi probabilitas
        proba = float(
            pipe.predict_proba(input_df)[0, 1]
        )

        # Menentukan status transaksi
        is_fraud = proba >= threshold

        # ==================================
        # 9. MENAMPILKAN HASIL
        # ==================================

        st.markdown("---")

        st.header("📊 Hasil Evaluasi Sistem")

        metric1, metric2 = st.columns(2)

        with metric1:
            st.metric(
                "Probabilitas Fraud",
                f"{proba:.2%}"
            )

        with metric2:
            st.metric(
                "Threshold Keputusan",
                f"{threshold:.2%}"
            )

        st.progress(proba)

        if is_fraud:

            st.error(
                "🚨 STATUS: TERINDIKASI FRAUD"
            )

            st.subheader("Rekomendasi Tindakan")

            st.markdown("""
            - Tahan otorisasi transaksi sementara.
            - Lakukan verifikasi OTP atau konfirmasi
              kepada pemegang kartu.
            - Lakukan pemeriksaan lebih lanjut.
            - Catat transaksi ke dalam log investigasi
              tim anti-fraud.
            """)

        else:

            st.success(
                "✅ STATUS: TRANSAKSI NORMAL"
            )

            st.subheader("Rekomendasi Tindakan")

            st.markdown("""
            - Transaksi tidak terindikasi fraud
              berdasarkan threshold model.
            - Transaksi dapat dilanjutkan sesuai
              prosedur otorisasi yang berlaku.
            """)

        # Menampilkan detail input
        with st.expander("Lihat Detail Data Transaksi"):

            st.dataframe(
                input_df,
                use_container_width=True
            )

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat melakukan prediksi: {e}"
        )

# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Sistem Deteksi Dini Transaksi Fraud Kartu Kredit | "
    "Machine Learning Deployment"
)
