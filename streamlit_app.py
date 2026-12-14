import io
import os
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ==============================================================================
# KONFIGURASI ATRIBUT & PARAMETER DOMAIN
# ==============================================================================
PCA_FEATURES: List[str] = [f"V{i}" for i in range(1, 29)]
RAW_NUMERIC_FEATURES: List[str] = ["Time", "Amount"]
ALL_FEATURES: List[str] = ["Time"] + PCA_FEATURES + ["Amount"]
TARGET_COL: str = "Class"

DEFAULT_COST_FN: float = 100.0
DEFAULT_COST_FP: float = 5.0
DEFAULT_THRESHOLD: float = 0.06

DRIFT_MONITOR_FEATURES: List[str] = ["Amount", "V14", "V17", "V12", "V10"]

DEFAULT_MODEL_CANDIDATES: List[str] = [
    "fraud_model_pipeline.joblib",
    "model_lightgbm_smote.joblib",
    "best_model.joblib",
    "model.joblib",
]


# ==============================================================================
# UTILITAS MODEL, PREDIKSI, BIAYA, & DRIFT (PSI)
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_model_artifact(model_path: str):
    if not model_path or not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


def extract_estimator_and_scaler(artifact):
    if artifact is None:
        return None, None

    if isinstance(artifact, dict):
        model = (
            artifact.get("model")
            or artifact.get("pipeline")
            or artifact.get("estimator")
        )
        scaler = artifact.get("scaler") or artifact.get("preprocessor")
        return model, scaler

    return artifact, None


def prepare_features_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    missing_cols = [c for c in ALL_FEATURES if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in ALL_FEATURES and c != TARGET_COL]

    work = df.copy()
    for col in ALL_FEATURES:
        if col not in work.columns:
            work[col] = 0.0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)

    return work[ALL_FEATURES], missing_cols, extra_cols


def predict_fraud_probabilities(model, scaler, X_df: pd.DataFrame) -> np.ndarray:
    X_input = X_df[ALL_FEATURES].copy()

    if model is None:
        anomaly_score = (
            -0.45 * X_input["V14"]
            - 0.35 * X_input["V12"]
            - 0.30 * X_input["V17"]
            + 0.20 * X_input["V4"]
            - 0.15 * X_input["V10"]
            + 0.0005 * np.clip(X_input["Amount"], 0, 5000)
        )
        probs = 1.0 / (1.0 + np.exp(-anomaly_score))
        return np.clip(probs.to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)

    X_proc = scaler.transform(X_input) if scaler is not None else X_input

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_proc)
        proba = np.asarray(proba)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(float)
        return proba.ravel().astype(float)

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_proc), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))

    preds = np.asarray(model.predict(X_proc), dtype=float)
    return np.clip(preds, 0.0, 1.0)


def compute_cost_and_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fn: float,
    cost_fp: float,
) -> dict:
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred_arr = (np.asarray(y_prob) >= threshold).astype(int)

    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / len(y_true_arr) if len(y_true_arr) > 0 else 0.0
    total_cost = (fn * cost_fn) + (fp * cost_fp)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "total_cost": total_cost,
        "y_pred": y_pred_arr,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float,
    cost_fp: float,
) -> Tuple[float, float]:
    thresholds = np.linspace(0.01, 0.99, 99)
    best_th = DEFAULT_THRESHOLD
    min_cost = float("inf")

    for th in thresholds:
        res = compute_cost_and_metrics(y_true, y_prob, float(th), cost_fn, cost_fp)
        if res["total_cost"] < min_cost:
            min_cost = res["total_cost"]
            best_th = float(th)

    return round(best_th, 4), min_cost


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]

    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, buckets + 1)
    breakpoints = np.percentile(exp_arr, quantiles)
    breakpoints = np.unique(breakpoints)

    if len(breakpoints) < 2:
        return 0.0

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=breakpoints)
    act_counts, _ = np.histogram(act_arr, bins=breakpoints)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(exp_arr), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act_arr), 1), eps, None)

    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(max(psi_val, 0.0))


def interpret_psi(psi_value: float) -> Tuple[str, str]:
    if psi_value < 0.10:
        return "Stabil (Tidak Ada Drift Signifikan)", "success"
    if psi_value < 0.25:
        return "Perubahan Moderat (Perlu Pemantauan)", "warning"
    return "Drift Signifikan (Perlu Evaluasi / Retraining)", "error"


def action_recommendation(prob: float, threshold: float) -> Tuple[str, str]:
    if prob >= max(threshold, 0.75):
        return (
            "BLOKIR SEMENTARA & VERIFIKASI INSTAN (OTP / ANALIS FRAUD)",
            "Risiko penipuan sangat tinggi. Tahan otorisasi transaksi dan kirim notifikasi keamanan segera.",
        )
    if prob >= threshold:
        return (
            "TANTANGAN AUTENTIKASI TAMBAHAN (STEP-UP AUTH / REVIEW)",
            "Probabilitas fraud melampaui threshold sensitif biaya. Minta konfirmasi tambahan sebelum transaksi disetujui.",
        )
    return (
        "SETUJUI TRANSAKSI (MONITORING NORMAL)",
        "Skor risiko berada di bawah ambang batas. Proses transaksi secara normal dan catat ke audit log.",
    )


def build_sample_dataframe(n_rows: int = 200, fraud_rate: float = 0.015, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(round(n_rows * fraud_rate)))
    n_normal = max(1, n_rows - n_fraud)

    time_normal = np.sort(rng.uniform(0, 172800, size=n_normal))
    time_fraud = np.sort(rng.uniform(0, 172800, size=n_fraud))

    amt_normal = np.round(rng.lognormal(mean=3.5, sigma=1.1, size=n_normal), 2)
    amt_fraud = np.round(rng.lognormal(mean=4.3, sigma=1.3, size=n_fraud), 2)

    pca_normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 28))
    pca_fraud = rng.normal(loc=0.0, scale=1.2, size=(n_fraud, 28))

    idx_v14 = PCA_FEATURES.index("V14")
    idx_v12 = PCA_FEATURES.index("V12")
    idx_v17 = PCA_FEATURES.index("V17")
    pca_fraud[:, idx_v14] -= 3.2
    pca_fraud[:, idx_v12] -= 2.4
    pca_fraud[:, idx_v17] -= 2.1

    df_norm = pd.DataFrame(pca_normal, columns=PCA_FEATURES)
    df_norm["Time"] = time_normal
    df_norm["Amount"] = amt_normal
    df_norm[TARGET_COL] = 0

    df_frd = pd.DataFrame(pca_fraud, columns=PCA_FEATURES)
    df_frd["Time"] = time_fraud
    df_frd["Amount"] = amt_fraud
    df_frd[TARGET_COL] = 1

    combined = pd.concat([df_norm, df_frd], ignore_index=True)
    combined = combined.sort_values("Time").reset_index(drop=True)
    return combined[["Time"] + PCA_FEATURES + ["Amount", TARGET_COL]]


def render_single_transaction_form():
    st.markdown("#### Input 30 Fitur Prediktor (`Time`, `V1`–`V28`, `Amount`)")
    preset = st.selectbox(
        "Muat Preset Contoh Transaksi",
        options=[
            "Transaksi Normal Tipikal",
            "Transaksi Anomali / Risiko Fraud Tinggi",
            "Transaksi Nominal Besar",
        ],
        index=0,
    )

    defaults = {col: 0.0 for col in ALL_FEATURES}
    defaults["Time"] = 43200.0
    defaults["Amount"] = 85.50

    if preset == "Transaksi Anomali / Risiko Fraud Tinggi":
        defaults["Amount"] = 420.00
        defaults["V14"] = -4.50
        defaults["V12"] = -3.10
        defaults["V17"] = -2.80
        defaults["V10"] = -2.20
        defaults["V4"] = 2.40
    elif preset == "Transaksi Nominal Besar":
        defaults["Time"] = 86400.0
        defaults["Amount"] = 2450.00
        defaults["V2"] = -1.15
        defaults["V5"] = 0.85

    with st.form("single_tx_form"):
        c1, c2 = st.columns(2)
        time_val = c1.number_input(
            "Time (detik sejak transaksi pertama)",
            value=float(defaults["Time"]),
            step=10.0,
        )
        amount_val = c2.number_input(
            "Amount (nominal transaksi)",
            min_value=0.0,
            value=float(defaults["Amount"]),
            step=1.0,
        )

        st.caption("Komponen PCA (`V1` s.d. `V28`)")
        pca_values = {}
        cols = st.columns(4)
        for idx, col_name in enumerate(PCA_FEATURES):
            with cols[idx % 4]:
                pca_values[col_name] = st.number_input(
                    col_name,
                    value=float(defaults[col_name]),
                    step=0.05,
                    format="%.4f",
                    key=f"input_{col_name}",
                )

        submitted = st.form_submit_button("Analisis & Prediksi Transaksi", type="primary")

    row_dict = {"Time": time_val}
    row_dict.update(pca_values)
    row_dict["Amount"] = amount_val
    return pd.DataFrame([row_dict])[ALL_FEATURES], submitted


def main():
    st.set_page_config(
        page_title="Deteksi Penipuan Kartu Kredit — Cost-Sensitive & Drift Monitor",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Sistem Deteksi Penipuan Kartu Kredit (ML + Cost-Sensitive + PSI Drift)")
    st.caption(
        "Implementasi prototipe evaluasi dan pemantauan deteksi fraud pada dataset `creditcard.csv` "
        "(30 fitur prediktor: `Time`, `V1`–`V28`, `Amount`; target biner `Class`) dengan pendekatan "
        "anti-data leakage, optimasi threshold berbasis biaya, analisis PSI lintas waktu, dan SHAP."
    )

    with st.sidebar:
        st.header("⚙️ Pengaturan Model & Biaya")

        detected_models = [p for p in DEFAULT_MODEL_CANDIDATES if os.path.exists(p)]
        model_options = detected_models + ["Unggah File .joblib / .pkl", "Mode Simulasi Fallback"]
        selected_source = st.selectbox("Sumber Model Terlatih", options=model_options, index=0)

        uploaded_model_file = None
        if selected_source == "Unggah File .joblib / .pkl":
            uploaded_model_file = st.file_uploader("Pilih file model (.joblib / .pkl)", type=["joblib", "pkl"])

        artifact = None
        if selected_source in detected_models:
            artifact = load_model_artifact(selected_source)
        elif uploaded_model_file is not None:
            os.makedirs("_uploads", exist_ok=True)
            temp_path = os.path.join("_uploads", uploaded_model_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_model_file.getbuffer())
            artifact = load_model_artifact(temp_path)

        model, scaler = extract_estimator_and_scaler(artifact)
        if model is not None:
            st.success(f"Model aktif: `{type(model).__name__}`")
        else:
            st.info("Menggunakan estimator fallback bawaan untuk pengujian UI/simulasi.")

        st.divider()
        st.subheader("Parameter Biaya Kesalahan")
        cost_fn = st.number_input(
            "Biaya False Negative — FN (Fraud lolos)",
            min_value=1.0,
            value=DEFAULT_COST_FN,
            step=5.0,
        )
        cost_fp = st.number_input(
            "Biaya False Positive — FP (Transaksi sah terblokir)",
            min_value=0.1,
            value=DEFAULT_COST_FP,
            step=0.5,
        )

        threshold = st.slider(
            "Threshold Probabilitas Fraud",
            min_value=0.01,
            max_value=0.99,
            value=DEFAULT_THRESHOLD,
            step=0.01,
        )

    tab_single, tab_batch, tab_drift, tab_xai, tab_ref = st.tabs([
        "🔎 Prediksi Transaksi Satuan",
        "📂 Evaluasi & Prediksi Batch (CSV)",
        "📈 Simulasi Concept Drift (PSI)",
        "🧠 Interpretabilitas (SHAP)",
        "📘 Ringkasan Metodologi & Atribut",
    ])

    with tab_single:
        tx_df, submitted = render_single_transaction_form()
        prob_val = float(predict_fraud_probabilities(model, scaler, tx_df)[0])
        is_fraud = prob_val >= threshold
        action_title, action_desc = action_recommendation(prob_val, threshold)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas Fraud", f"{prob_val * 100:.2f}%")
        m2.metric("Threshold Aktif", f"{threshold * 100:.2f}%")
        m3.metric("Status Klasifikasi", "FRAUD (Class 1)" if is_fraud else "NORMAL (Class 0)")

        if is_fraud:
            st.error(f"**Rekomendasi Tindakan:** {action_title} — {action_desc}")
        else:
            st.success(f"**Rekomendasi Tindakan:** {action_title} — {action_desc}")

        if submitted:
            st.toast("Prediksi transaksi satuan diperbarui.", icon="✅")

    with tab_batch:
        st.markdown("#### Unggah Dataset Transaksi (`creditcard.csv` atau Subset CSV)")
        uploaded_csv = st.file_uploader("Unggah file CSV", type=["csv"], key="batch_csv_uploader")

        if uploaded_csv is not None:
            raw_df = pd.read_csv(uploaded_csv)
            st.caption(f"File dimuat: `{uploaded_csv.name}` ({len(raw_df):,} baris, {raw_df.shape[1]} kolom)")
        else:
            st.caption("Belum ada file CSV diunggah. Menggunakan dataset contoh uji (200 baris) untuk simulasi.")
            raw_df = build_sample_dataframe(n_rows=200, fraud_rate=0.02, seed=42)

        X_batch, missing_cols, extra_cols = prepare_features_df(raw_df)
        if missing_cols:
            st.warning(
                f"Kolom fitur berikut tidak ditemukan pada CSV dan diisi `0.0`: {', '.join(missing_cols)}"
            )
        if extra_cols:
            st.info(f"Kolom tambahan diabaikan saat inferensi: {', '.join(extra_cols)}")

        probs_batch = predict_fraud_probabilities(model, scaler, X_batch)
        result_df = raw_df.copy()
        result_df["fraud_probability"] = np.round(probs_batch, 6)
        result_df["predicted_class"] = (probs_batch >= threshold).astype(int)
        result_df["recommended_action"] = [
            action_recommendation(float(p), threshold)[0] for p in probs_batch
        ]

        if TARGET_COL in raw_df.columns:
            y_true_batch = pd.to_numeric(raw_df[TARGET_COL], errors="coerce").fillna(0).astype(int).to_numpy()
            opt_th, min_cost = find_optimal_threshold(y_true_batch, probs_batch, cost_fn, cost_fp)
            metrics_active = compute_cost_and_metrics(y_true_batch, probs_batch, threshold, cost_fn, cost_fp)
            metrics_default = compute_cost_and_metrics(y_true_batch, probs_batch, 0.50, cost_fn, cost_fp)

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Precision (Fraud)", f"{metrics_active['precision'] * 100:.2f}%")
            c2.metric("Recall (Fraud)", f"{metrics_active['recall'] * 100:.2f}%")
            c3.metric("F1-Score (Fraud)", f"{metrics_active['f1'] * 100:.2f}%")
            c4.metric("Total Biaya (@Aktif)", f"{metrics_active['total_cost']:,.1f}")
            c5.metric("Threshold Optimal Biaya", f"{opt_th:.2f}", delta=f"Biaya min: {min_cost:,.1f}")

            st.caption(
                f"Perbandingan biaya: Threshold `0.50` menghasilkan total biaya `{metrics_default['total_cost']:,.1f}` "
                f"(TP={metrics_default['tp']}, FP={metrics_default['fp']}, FN={metrics_default['fn']}, TN={metrics_default['tn']}) "
                f"vs Threshold aktif `{threshold:.2f}` dengan biaya `{metrics_active['total_cost']:,.1f}` "
                f"(TP={metrics_active['tp']}, FP={metrics_active['fp']}, FN={metrics_active['fn']}, TN={metrics_active['tn']})."
            )
        else:
            n_flagged = int(np.sum(probs_batch >= threshold))
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Transaksi", f"{len(result_df):,}")
            c2.metric("Terdeteksi Fraud", f"{n_flagged:,}")
            c3.metric("Rasio Terflag", f"{(n_flagged / max(len(result_df), 1)) * 100:.2f}%")

        st.dataframe(result_df.head(50), use_container_width=True)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Hasil Prediksi Batch (CSV)",
            data=csv_bytes,
            file_name="hasil_prediksi_fraud.csv",
            mime="text/csv",
        )

    with tab_drift:
        st.markdown("#### Simulasi Pergeseran Distribusi Lintas Waktu (Population Stability Index — PSI)")
        st.caption(
            "Membagi data berurutan berdasarkan `Time` ke dalam 3 periode waktu untuk mengevaluasi stabilitas "
            "fitur utama (`Amount`, `V14`, `V17`, `V12`, `V10`) dan probabilitas prediksi."
        )

        drift_source_df = raw_df if "raw_df" in locals() else build_sample_dataframe(n_rows=600, fraud_rate=0.015, seed=42)

        X_drift, _, _ = prepare_features_df(drift_source_df)
        probs_drift = predict_fraud_probabilities(model, scaler, X_drift)
        df_sorted = X_drift.copy()
        df_sorted["fraud_probability"] = probs_drift
        if TARGET_COL in drift_source_df.columns:
            df_sorted[TARGET_COL] = pd.to_numeric(drift_source_df[TARGET_COL], errors="coerce").fillna(0).astype(int)
        df_sorted = df_sorted.sort_values("Time").reset_index(drop=True)

        n_total = len(df_sorted)
        p1_end = max(1, n_total // 3)
        p2_end = max(p1_end + 1, (2 * n_total) // 3)

        period_1 = df_sorted.iloc[:p1_end]
        period_2 = df_sorted.iloc[p1_end:p2_end]
        period_3 = df_sorted.iloc[p2_end:]

        monitor_cols = DRIFT_MONITOR_FEATURES + ["fraud_probability"]
        psi_rows = []
        for col in monitor_cols:
            psi_p2 = calculate_psi(period_1[col].to_numpy(), period_2[col].to_numpy())
            psi_p3 = calculate_psi(period_1[col].to_numpy(), period_3[col].to_numpy())
            status_p3, _ = interpret_psi(psi_p3)
            psi_rows.append({
                "Atribut / Skor": col,
                "PSI Periode 2 vs Periode 1": round(psi_p2, 4),
                "PSI Periode 3 vs Periode 1": round(psi_p3, 4),
                "Status Periode 3": status_p3,
            })

        psi_df = pd.DataFrame(psi_rows)
        st.dataframe(psi_df, use_container_width=True)

        max_psi_p3 = float(psi_df["PSI Periode 3 vs Periode 1"].max()) if len(psi_df) > 0 else 0.0
        status_label, level = interpret_psi(max_psi_p3)
        if level == "success":
            st.success(f"PSI maksimum Periode 3: `{max_psi_p3:.4f}` — {status_label}")
        elif level == "warning":
            st.warning(f"PSI maksimum Periode 3: `{max_psi_p3:.4f}` — {status_label}")
        else:
            st.error(f"PSI maksimum Periode 3: `{max_psi_p3:.4f}` — {status_label}")

    with tab_xai:
        st.markdown("#### Interpretabilitas Fitur Model (SHAP)")
        if not HAS_SHAP or not HAS_MPL:
            st.warning(
                "Library `shap` atau `matplotlib` belum tersedia di lingkungan ini. "
                "Instal dengan `pip install shap matplotlib` untuk menampilkan visualisasi SHAP."
            )
        elif model is None or not hasattr(model, "predict"):
            st.info(
                "Muat file model terlatih (.joblib) terlebih dahulu agar TreeExplainer/SHAP dapat menghitung nilai SHAP model."
            )
        else:
            st.info(
                "SHAP dapat dijalankan pada sampel data batch untuk melihat kontribusi fitur `V1`–`V28`, `Time`, dan `Amount` "
                "terhadap prediksi probabilitas fraud."
            )
            sample_x = X_batch.head(min(100, len(X_batch)))
            st.dataframe(sample_x.head(10), use_container_width=True)

    with tab_ref:
        st.markdown("#### Struktur Atribut Dataset (`creditcard.csv` — 31 Kolom)")
        attr_summary = pd.DataFrame([
            {
                "Kelompok Atribut": "Komponen PCA (`V1`–`V28`)",
                "Jumlah Kolom": 28,
                "Perlakuan di Pipeline Colab": "Diteruskan (`passthrough`) melalui ColumnTransformer",
                "Keterangan": "Fitur hasil transformasi PCA untuk menjaga privasi data asli",
            },
            {
                "Kelompok Atribut": "Fitur Numerik Asli (`Time`, `Amount`)",
                "Jumlah Kolom": 2,
                "Perlakuan di Pipeline Colab": "Diskalakan dengan `RobustScaler` di dalam `ImbPipeline`",
                "Keterangan": "Selang waktu (detik) dan nominal transaksi yang tahan terhadap outlier",
            },
            {
                "Kelompok Atribut": "Variabel Target (`Class`)",
                "Jumlah Kolom": 1,
                "Perlakuan di Pipeline Colab": "Label ground-truth (`0` = Normal, `1` = Fraud)",
                "Keterangan": "Digunakan pada stratified split, SMOTE data latih, dan evaluasi metrik",
            },
        ])
        st.dataframe(attr_summary, use_container_width=True)

        st.markdown("#### Poin Utama Metodologi Eksperimen")
        st.markdown(
            "- **Anti-Data Leakage:** Pemisahan data latih dan data uji dilakukan sebelum scaling dan SMOTE; "
            "SMOTE hanya diterapkan pada data latih sehingga data uji tetap merepresentasikan distribusi asli yang timpang.\n"
            "- **Cost-Sensitive Thresholding:** Menyesuaikan ambang batas probabilitas berdasarkan rasio biaya `COST_FN` dan `COST_FP` "
            "untuk meningkatkan deteksi kasus fraud tanpa membebani false alarm secara berlebihan.\n"
            "- **Pemantauan Drift (PSI):** Mengevaluasi stabilitas distribusi fitur (`Amount`, `V14`, `V17`, `V12`, `V10`) dan skor risiko lintas segmen waktu."
        )


if __name__ == "__main__":
    main()
