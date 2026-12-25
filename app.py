"""Aplikasi Streamlit: Prediksi Pengajuan Retur Pesanan E-Commerce."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Import modul bersama agar unpickle OutlierClipper selalu berhasil
import src.preprocessing  # noqa: F401

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
META_PATH = ROOT_DIR / "models" / "model_metadata.json"
COMP_PATH = ROOT_DIR / "reports" / "model_comparison.csv"
SUMMARY_PATH = ROOT_DIR / "reports" / "summary_metrics.json"
BAR_CHART_PATH = ROOT_DIR / "reports" / "model_comparison_bars.png"
ROC_PR_PATH = ROOT_DIR / "reports" / "roc_pr_curves_tuned.png"
FI_CHART_PATH = ROOT_DIR / "reports" / "feature_importance.png"

st.set_page_config(
    page_title="Prediksi Retur Pesanan E-Commerce",
    page_icon="📦",
    layout="wide",
)


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


@st.cache_data
def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def format_label(col: str) -> str:
    return col.replace("_", " ").title()


def init_form_state(schema: dict[str, Any], preset: dict[str, Any] | None = None) -> None:
    for col, info in schema.items():
        key = f"input_{col}"
        if preset and col in preset and preset[col] is not None:
            st.session_state[key] = preset[col]
        elif key not in st.session_state:
            if info["type"] in ("categorical", "ordinal"):
                st.session_state[key] = info["default"]
            else:
                st.session_state[key] = float(info["median"])


st.title("📦 Prediksi Pengajuan Retur Pesanan E-Commerce")
st.caption(
    "Capstone Project Bimbingan Karir — Klasifikasi Risiko Retur Pesanan menggunakan "
    "Machine Learning (9 Model: 3 Kategori × 3 Skenario)."
)

# Validasi ketersediaan artefak model
if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "Artefak model belum ditemukan (`models/best_model.joblib` atau "
        "`models/model_metadata.json`). Jalankan seluruh sel di "
        "`ecommerce_return.ipynb` terlebih dahulu."
    )
    st.stop()

model = load_model(MODEL_PATH)
metadata = load_json(META_PATH)
feature_cols = metadata["feature_columns"]
feature_schema = metadata["feature_schema"]
preset_examples = metadata.get("preset_examples", {})
default_threshold = float(metadata.get("optimal_threshold", 0.50))

# Sidebar informasi model
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.markdown(f"**Model Terbaik:** `{metadata['model_key']}`")
    st.markdown(f"**Kategori:** {metadata['category']}")
    st.markdown(f"**Skenario:** {metadata['scenario']}")
    m = metadata["metrics"]
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("F1-Score", f"{m['f1_score']:.3f}")
    col_s2.metric("Recall", f"{m['recall']:.3f}")
    col_s3, col_s4 = st.columns(2)
    col_s3.metric("Precision", f"{m['precision']:.3f}")
    col_s4.metric("ROC-AUC", f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "-")
    st.divider()
    threshold = st.slider(
        "Threshold Klasifikasi",
        min_value=0.10,
        max_value=0.90,
        value=round(default_threshold, 2),
        step=0.01,
        help="Semakin rendah threshold, semakin sensitif model menangkap potensi retur (Recall naik, Precision bisa turun).",
    )
    st.caption(
        f"Optimal F1 threshold (dari notebook): `{default_threshold:.2f}`\n\n"
        "Fitur leakage seperti `return_reason` dan ID `order_id` tidak digunakan."
    )

tab_pred, tab_batch, tab_perf = st.tabs(
    ["🔮 Prediksi Satuan", "📂 Prediksi Batch (CSV)", "📊 Performa & Insight Model"]
)

# ---------------------------------------------------------------------------
# TAB 1: PREDIKSI SATUAN
# ---------------------------------------------------------------------------
with tab_pred:
    st.subheader("Input Karakteristik Pesanan")
    init_form_state(feature_schema)

    pcol1, pcol2, pcol3 = st.columns([1, 1, 3])
    if pcol1.button("Gunakan Contoh Risiko Rendah", use_container_width=True):
        if "low_risk" in preset_examples:
            init_form_state(feature_schema, preset_examples["low_risk"])
            st.rerun()
    if pcol2.button("Gunakan Contoh Risiko Tinggi", use_container_width=True):
        if "high_risk" in preset_examples:
            init_form_state(feature_schema, preset_examples["high_risk"])
            st.rerun()

    with st.form("prediction_form"):
        grid_cols = st.columns(3)
        user_inputs: dict[str, Any] = {}
        for idx, col in enumerate(feature_cols):
            info = feature_schema[col]
            key = f"input_{col}"
            with grid_cols[idx % 3]:
                if info["type"] in ("categorical", "ordinal"):
                    opts = info["options"]
                    curr = st.session_state.get(key, info["default"])
                    if curr not in opts:
                        curr = opts[0]
                    user_inputs[col] = st.selectbox(
                        format_label(col),
                        options=opts,
                        index=opts.index(curr),
                        key=key,
                    )
                else:
                    min_v = float(info["min"])
                    max_v = max(float(info["max"]), min_v + 1.0)
                    curr_v = float(st.session_state.get(key, info["median"]))
                    curr_v = min(max(curr_v, min_v), max_v * 2.0)
                    user_inputs[col] = st.number_input(
                        format_label(col),
                        min_value=min_v,
                        max_value=max_v * 2.0,
                        value=curr_v,
                        key=key,
                    )

        submitted = st.form_submit_button("Prediksi Risiko Retur", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([user_inputs], columns=feature_cols)
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(input_df)[0, 1])
            pred = int(proba >= threshold)
        else:
            pred = int(model.predict(input_df)[0])
            proba = float(pred)

        st.divider()
        rcol1, rcol2 = st.columns([1.2, 1.8])
        with rcol1:
            if pred == 1:
                st.error("⚠️ **Prediksi: BERPOTENSI RETUR (1)**")
            else:
                st.success("✅ **Prediksi: TIDAK BERPOTENSI RETUR (0)**")
            st.metric("Probabilitas Risiko Retur", f"{proba * 100:.1f}%")
            st.progress(min(max(proba, 0.0), 1.0))

        with rcol2:
            st.markdown("#### Rekomendasi Tindak Lanjut")
            if pred == 1:
                st.markdown(
                    "- Lakukan **quality check** tambahan sebelum paket dikirim atau serah terima kurir.\n"
                    "- Prioritaskan pemantauan pengiriman dan berikan notifikasi proaktif bila ada potensi keterlambatan.\n"
                    "- Siapkan tim layanan pelanggan agar keluhan dapat diselesaikan sebelum berkembang menjadi retur."
                )
            else:
                st.markdown(
                    "- Pesanan dapat diproses dengan **alur standar**.\n"
                    "- Tetap jaga ketepatan waktu pemrosesan gudang dan kualitas pengemasan untuk mempertahankan kepuasan pelanggan."
                )

# ---------------------------------------------------------------------------
# TAB 2: BATCH PREDICTION (CSV)
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Prediksi Massal dari File CSV")
    st.markdown(
        "Unggah file CSV yang memiliki kolom fitur yang sama dengan model "
        "(tanpa wajib menyertakan `order_id` atau `return_reason`)."
    )
    with st.expander("Lihat daftar kolom yang diharapkan model"):
        st.code(", ".join(feature_cols))

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing_cols = [c for c in feature_cols if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom berikut belum ada di file CSV: {missing_cols}")
        else:
            X_batch = batch_df[feature_cols].copy()
            if hasattr(model, "predict_proba"):
                probas = model.predict_proba(X_batch)[:, 1]
                preds = (probas >= threshold).astype(int)
            else:
                preds = model.predict(X_batch).astype(int)
                probas = preds.astype(float)

            out_df = batch_df.copy()
            out_df["return_probability"] = np.round(probas, 4)
            out_df["return_prediction"] = preds
            out_df["risk_label"] = np.where(preds == 1, "Berpotensi Retur", "Tidak Berpotensi Retur")

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Pesanan", f"{len(out_df):,}")
            c2.metric("Diprediksi Retur", f"{int(preds.sum()):,}")
            c3.metric("Persentase Risiko", f"{preds.mean() * 100:.1f}%")

            st.dataframe(out_df.head(20), use_container_width=True)
            st.download_button(
                "Download Hasil Prediksi (CSV)",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_retur.csv",
                mime="text/csv",
                use_container_width=True,
            )

# ---------------------------------------------------------------------------
# TAB 3: PERFORMA & INSIGHT MODEL
# ---------------------------------------------------------------------------
with tab_perf:
    st.subheader("Perbandingan 9 Model (3 Kategori × 3 Skenario)")
    if COMP_PATH.exists():
        comp_df = load_csv(COMP_PATH)
        st.dataframe(
            comp_df[
                [
                    "Kategori",
                    "Model",
                    "Skenario",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-Score",
                    "ROC-AUC",
                    "PR-AUC",
                ]
            ].style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                    "PR-AUC": "{:.4f}",
                }
            ),
            use_container_width=True,
        )

    if SUMMARY_PATH.exists():
        summary = load_json(SUMMARY_PATH)
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Data Mentah", f"{summary['raw_rows']:,} baris")
        sc2.metric("Duplikat Dihapus (no ID)", f"{summary['duplicate_rows_no_id']:,} baris")
        sc3.metric("Leakage `return_reason`", f"{summary['return_reason_leakage_match_pct']:.1f}% match")

    img_col1, img_col2 = st.columns(2)
    if BAR_CHART_PATH.exists():
        img_col1.image(str(BAR_CHART_PATH), caption="Perbandingan Metrik 9 Model", use_container_width=True)
    if ROC_PR_PATH.exists():
        img_col2.image(str(ROC_PR_PATH), caption="Kurva ROC & Precision-Recall (Model Tuned)", use_container_width=True)

    if FI_CHART_PATH.exists():
        st.subheader("Faktor Paling Berpengaruh (Permutation Importance)")
        st.image(str(FI_CHART_PATH), caption=f"Top 15 Fitur — {metadata['model_key']}", use_container_width=True)
