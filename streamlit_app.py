import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

st.set_page_config(
    page_title="Sistem Deteksi Fraud Kartu Kredit",
    page_icon="🛡️",
    layout="wide",
)

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


@st.cache_resource
def load_or_build_model():
    """Memuat artefak model dari Colab jika tersedia, atau membangun pipeline fallback."""
    model_candidates = [
        "fraud_pipeline.joblib",
        "best_fraud_model.joblib",
        "model.joblib",
    ]
    for path in model_candidates:
        if os.path.exists(path):
            artifact = joblib.load(path)
            if isinstance(artifact, dict) and "model" in artifact:
                return artifact["model"], "Artefak Model Terlatih (.joblib)", artifact.get("metrics")
            return artifact, f"Artefak Model Terlatih ({path})", None

    # Fallback: bangkitkan data sintetis berpola PCA (V1-V28, Time, Amount) agar app tetap siap demo
    rng = np.random.default_rng(42)
    n_legit, n_fraud = 2400, 120

    X_legit = rng.normal(loc=0.0, scale=1.0, size=(n_legit, 28))
    time_legit = rng.uniform(0, 172800, size=(n_legit, 1))
    amt_legit = rng.exponential(scale=85.0, size=(n_legit, 1))

    X_fraud = rng.normal(loc=0.0, scale=1.3, size=(n_fraud, 28))
    # Geser fitur utama fraud sesuai temuan artikel (V14, V12, V17, V11, V4)
    X_fraud[:, 13] -= 4.2  # V14
    X_fraud[:, 11] -= 3.8  # V12
    X_fraud[:, 16] -= 3.5  # V17
    X_fraud[:, 10] += 2.6  # V11
    X_fraud[:, 3] += 2.4   # V4
    time_fraud = rng.uniform(0, 172800, size=(n_fraud, 1))
    amt_fraud = rng.exponential(scale=120.0, size=(n_fraud, 1))

    legit_df = pd.DataFrame(
        np.hstack([time_legit, X_legit, amt_legit]), columns=FEATURE_COLS
    )
    fraud_df = pd.DataFrame(
        np.hstack([time_fraud, X_fraud, amt_fraud]), columns=FEATURE_COLS
    )

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    y = np.array([0] * n_legit + [1] * n_fraud)

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[("scaler", RobustScaler(), ["Time", "Amount"])],
        remainder="passthrough",
    )

    pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=150,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    eval_info = {
        "pr_auc": average_precision_score(y_test, y_prob),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "cm": (tn, fp, fn, tp),
    }
    return pipe, "Pipeline Demo Otomatis (RobustScaler + ExtraTrees Balanced)", eval_info


model, model_source, eval_metrics = load_or_build_model()

# ================= SIDEBAR =================
st.sidebar.header("⚙️ Pengaturan Keputusan")
st.sidebar.write(
    "Model menggunakan **Pipeline terisolasi** untuk mencegah *Data Leakage* "
    "dan menangani ketimpangan kelas ekstrem (*imbalanced data*)."
)
threshold = st.sidebar.slider(
    "Ambang Batas Risiko Fraud (Threshold)",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
)
cost_fn = st.sidebar.number_input("Estimasi Kerugian Fraud Lolos (FN)", value=500, step=50)
cost_fp = st.sidebar.number_input("Estimasi Biaya Investigasi Alert (FP)", value=10, step=5)

# ================= HEADER =================
st.caption("CRISP-DM FASE 6: DEPLOYMENT & INTERACTIVE TESTING GUI")
st.title("🛡️ Sistem Deteksi Dini Transaksi Fraud Kartu Kredit")
st.markdown(f"**Arsitektur Aktif:** `{model_source}` | **Threshold Aktif:** `{threshold:.2f}`")

tab1, tab2, tab3 = st.tabs(
    [
        "1. Testing Prediksi Individu (Real-Time)",
        "2. Batch Testing via Upload CSV",
        "3. Ringkasan Evaluasi & Penanganan Imbalance",
    ]
)

# ================= TAB 1: INDIVIDU =================
with tab1:
    st.subheader("Simulasi Input Transaksi Baru (30 Fitur: Time, V1–V28, Amount)")
    st.write(
        "Masukkan karakteristik transaksi di bawah ini. Data otomatis melewati tahap "
        "**Scaling (`Time`, `Amount`) → Prediksi Model** di dalam *Pipeline*."
    )

    preset = st.radio(
        "Pilih Contoh Cepat (Preset):",
        ["Transaksi Normal (Legitimate)", "Transaksi Mencurigakan (Indikasi Fraud)"],
        horizontal=True,
    )

    default_v = {f"V{i}": 0.0 for i in range(1, 29)}
    default_time = 45000.0
    default_amt = 55.0

    if preset == "Transaksi Mencurigakan (Indikasi Fraud)":
        default_v.update({"V14": -6.5, "V12": -5.8, "V17": -5.2, "V11": 3.8, "V4": 3.4, "V10": -4.1})
        default_amt = 320.0

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("**A. Informasi Waktu & Nilai Transaksi**")
        c1, c2 = st.columns(2)
        time_val = c1.number_input("Time (detik sejak transaksi pertama)", value=default_time, step=100.0)
        amt_val = c2.number_input("Amount (nominal transaksi)", value=default_amt, min_value=0.0, step=10.0)

        st.markdown("**B. Fitur Utama Hasil PCA (Paling Berpengaruh di SHAP)**")
        p1, p2, p3 = st.columns(3)
        v14 = p1.number_input("V14", value=float(default_v["V14"]), step=0.5)
        v12 = p2.number_input("V12", value=float(default_v["V12"]), step=0.5)
        v17 = p3.number_input("V17", value=float(default_v["V17"]), step=0.5)

        p4, p5, p6 = st.columns(3)
        v11 = p4.number_input("V11", value=float(default_v["V11"]), step=0.5)
        v4 = p5.number_input("V4", value=float(default_v["V4"]), step=0.5)
        v10 = p6.number_input("V10", value=float(default_v["V10"]), step=0.5)

        with st.expander("Lihat / Ubah Fitur PCA Lainnya (V1–V28)"):
            other_vals = {}
            cols_other = st.columns(4)
            idx_c = 0
            for i in range(1, 29):
                fname = f"V{i}"
                if fname in {"V14", "V12", "V17", "V11", "V4", "V10"}:
                    continue
                other_vals[fname] = cols_other[idx_c % 4].number_input(
                    fname, value=float(default_v[fname]), step=0.2, key=f"in_{fname}"
                )
                idx_c += 1

        row_dict = {"Time": time_val, "Amount": amt_val, "V14": v14, "V12": v12, "V17": v17, "V11": v11, "V4": v4, "V10": v10}
        row_dict.update(other_vals)
        input_df = pd.DataFrame([[row_dict[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)

    with col_right:
        st.markdown("### Hasil Inferensi Model")
        prob_fraud = float(model.predict_proba(input_df)[:, 1][0])
        is_fraud = prob_fraud >= threshold

        if is_fraud:
            st.error(f"🚨 STATUS: TERINDIKASI FRAUD\n\nProbabilitas Fraud: **{prob_fraud*100:.2f}%**")
            st.markdown(
                "**Rekomendasi Tindakan (Business Action):**\n"
                "- Tahan otorisasi transaksi sementara.\n"
                "- Kirim verifikasi OTP / konfirmasi ke pemegang kartu.\n"
                "- Catat ke log investigasi tim *anti-fraud*."
            )
        else:
            st.success(f"✅ STATUS: TRANSAKSI AMAN (LEGITIMATE)\n\nProbabilitas Fraud: **{prob_fraud*100:.2f}%**")
            st.markdown(
                "**Rekomendasi Tindakan:**\n"
                "- Transaksi dapat diproses secara normal.\n"
                "- Tetap pantau pola anomali sesi berikutnya."
            )

    with st.expander("Lihat Payload Input Mentah (30 Fitur)"):
        st.dataframe(input_df, use_container_width=True)

# ================= TAB 2: BATCH CSV =================
with tab2:
    st.subheader("Pengujian Massal (Batch Prediction) via Upload CSV")
    st.write(
        "Unggah file CSV transaksi yang memiliki kolom `Time`, `V1`–`V28`, dan `Amount` "
        "(kolom `Class` bersifat opsional), atau gunakan sampel uji bawaan."
    )

    uploaded_file = st.file_uploader("Upload file CSV transaksi", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
    else:
        st.info("Menggunakan 10 sampel transaksi uji bawaan.")
        rng_b = np.random.default_rng(7)
        sample_mat = rng_b.normal(0, 1, size=(10, 28))
        # Jadikan 3 baris terindikasi fraud
        for r in [1, 4, 7]:
            sample_mat[r, 13] = -6.2
            sample_mat[r, 11] = -5.4
            sample_mat[r, 16] = -4.9
        batch_df = pd.DataFrame(
            np.hstack([rng_b.uniform(100, 150000, (10, 1)), sample_mat, rng_b.uniform(5, 450, (10, 1))]),
            columns=FEATURE_COLS,
        )

    missing_cols = [c for c in FEATURE_COLS if c not in batch_df.columns]
    if missing_cols:
        st.error(f"Kolom berikut tidak ditemukan pada CSV: {missing_cols}")
    else:
        probs_batch = model.predict_proba(batch_df[FEATURE_COLS])[:, 1]
        preds_batch = (probs_batch >= threshold).astype(int)

        result_df = batch_df.copy()
        result_df["Prob_Fraud (%)"] = np.round(probs_batch * 100, 2)
        result_df["Prediksi_Status"] = np.where(preds_batch == 1, "🚨 Fraud", "✅ Aman")

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Transaksi Diuji", f"{len(result_df)} transaksi")
        m2.metric("Terdeteksi Fraud", f"{int(preds_batch.sum())} transaksi")
        m3.metric("Status Aman", f"{int((preds_batch == 0).sum())} transaksi")

        st.dataframe(
            result_df[["Time", "Amount", "V14", "V12", "V17", "Prob_Fraud (%)", "Prediksi_Status"]],
            use_container_width=True,
        )

        csv_out = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Hasil Prediksi Batch (CSV)",
            data=csv_out,
            file_name="hasil_prediksi_fraud.csv",
            mime="text/csv",
        )

# ================= TAB 3: EVALUASI =================
with tab3:
    st.subheader("Verifikasi Kualitas Model & Penanganan Imbalanced Data")
    st.write(
        "Dataset `creditcard.csv` memiliki rasio fraud ~**0,172%** (492 dari 284.807 transaksi). "
        "Evaluasi difokuskan pada **PR-AUC**, **Recall**, **Precision**, dan **F1-Score**, bukan sekadar Accuracy."
    )

    if eval_metrics is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PR-AUC", f"{eval_metrics['pr_auc']:.4f}")
        c2.metric("ROC-AUC", f"{eval_metrics['roc_auc']:.4f}")
        c3.metric("Recall (Fraud)", f"{eval_metrics['recall']:.4f}")
        c4.metric("F1-Score (Fraud)", f"{eval_metrics['f1']:.4f}")

        tn, fp, fn, tp = eval_metrics["cm"]
        st.markdown("**Confusion Matrix (Data Uji Validasi):**")
        cm_table = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Aktual: Aman (0)", "Aktual: Fraud (1)"],
            columns=["Prediksi: Aman (0)", "Prediksi: Fraud (1)"],
        )
        st.table(cm_table)
        total_cost = (fn * cost_fn) + (fp * cost_fp)
        st.info(f"Estimasi Total Biaya Kesalahan (@Threshold 0.50): **${total_cost:,}** (FN={fn} × ${cost_fn} + FP={fp} × ${cost_fp})")

    st.markdown(
        "**Ringkasan Metodologi CRISP-DM & Artikel Rujukan:**\n"
        "- **Anti-Data Leakage:** Pembagian `train_test_split` dilakukan sebelum *scaling* dan *resampling*.\n"
        "- **Penanganan Imbalance:** Menguji *SMOTE*, *Class Weighting*, *Undersampling*, serta *Mahalanobis Distance SMOTE-ENN*.\n"
        "- **Explainable AI (XAI):** Fitur `V14`, `V12`, `V17`, `V11`, dan `V4` konsisten menjadi indikator utama risiko fraud."
    )
