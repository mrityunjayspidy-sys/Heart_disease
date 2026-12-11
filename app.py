import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from report_parser import (
    FEATURE_COLUMNS,
    analyze_patient_risk,
    extract_text_from_image,
    parse_csv_report,
    parse_report_text,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_pipeline.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(page_title="Heart Disease Predictor", layout="wide")

st.title("Heart Disease Diagnostic Assistant")
st.write(
    "Upload a patient report (CSV or medical report image) to extract clinical metrics "
    "and analyze heart disease risk, or enter values manually."
)


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner="Extracting text from report image...")
def cached_image_extraction(image_bytes: bytes) -> tuple[str, dict[str, object], list[str]]:
    ocr_text = extract_text_from_image(image_bytes)
    extracted_dict, extracted_fields = parse_report_text(ocr_text)
    return ocr_text, extracted_dict, extracted_fields


def predict_dataframe(pipeline, feature_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    preds = pipeline.predict(feature_df[FEATURE_COLUMNS])
    probs = pipeline.predict_proba(feature_df[FEATURE_COLUMNS])[:, 1]
    return preds, probs


def render_patient_analysis(row_dict: dict[str, object], prediction: int, probability: float) -> None:
    analysis = analyze_patient_risk(row_dict, probability)

    st.divider()
    if prediction == 1:
        st.error(
            f"**{analysis['risk_tier']}** — Heart disease indicated "
            f"(Estimated probability: **{probability:.1%}**)"
        )
    elif probability >= 0.35:
        st.warning(
            f"**{analysis['risk_tier']}** — Borderline profile "
            f"(Estimated probability: **{probability:.1%}**)"
        )
    else:
        st.success(
            f"**{analysis['risk_tier']}** — Low heart disease risk indicated "
            f"(Estimated probability: **{probability:.1%}**)"
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Key Risk Factors Observed")
        if analysis["risk_factors"]:
            for item in analysis["risk_factors"]:
                st.markdown(f"- {item}")
        else:
            st.write("No major clinical risk flags observed.")

    with col_b:
        st.subheader("Favorable / Normal Findings")
        if analysis["favorable_factors"]:
            for item in analysis["favorable_factors"]:
                st.markdown(f"- {item}")
        else:
            st.write("No specific favorable indicators recorded.")

    if analysis["imputed_fields"]:
        st.info(
            "Missing/unprovided fields automatically imputed by the pipeline: "
            + ", ".join(analysis["imputed_fields"])
        )

    st.caption(
        "Note: For clinical decision support demonstration only; not a substitute for professional medical diagnosis."
    )


def render_manual_inputs(defaults: dict[str, object] | None = None, key_prefix: str = "manual") -> dict[str, object]:
    d = defaults or {}

    def _num_default(key: str, fallback: float, min_v: float, max_v: float) -> float:
        val = d.get(key)
        if val is None or pd.isna(val):
            return fallback
        return float(min(max(float(val), min_v), max_v))

    def _idx(options: list[str], value: object, default_idx: int = 0) -> int:
        if value is not None and not pd.isna(value) and value in options:
            return options.index(value)
        return default_idx

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=110,
            value=int(_num_default("age", 54, 18, 110)),
            key=f"{key_prefix}_age",
        )
        sex_opts = ["Male", "Female"]
        sex = st.selectbox(
            "Sex",
            sex_opts,
            index=_idx(sex_opts, d.get("sex"), 0),
            key=f"{key_prefix}_sex",
        )
        cp_opts = ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
        cp = st.selectbox(
            "Chest Pain Type",
            cp_opts,
            index=_idx(cp_opts, d.get("cp"), 0),
            key=f"{key_prefix}_cp",
        )
        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=60,
            max_value=250,
            value=int(_num_default("trestbps", 130, 60, 250)),
            key=f"{key_prefix}_trestbps",
        )
        chol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            min_value=80,
            max_value=650,
            value=int(_num_default("chol", 230, 80, 650)),
            key=f"{key_prefix}_chol",
        )
        fbs_map = {"False": "No (<= 120 mg/dl)", "True": "Yes (> 120 mg/dl)"}
        fbs_opts = ["No (<= 120 mg/dl)", "Yes (> 120 mg/dl)", "Unknown"]
        fbs_default = fbs_map.get(str(d.get("fbs")), "Unknown" if "fbs" in d and pd.isna(d.get("fbs")) else "No (<= 120 mg/dl)")
        fbs_choice = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            fbs_opts,
            index=_idx(fbs_opts, fbs_default, 0),
            key=f"{key_prefix}_fbs",
        )
        restecg_opts = ["normal", "st-t abnormality", "lv hypertrophy", "Unknown"]
        restecg_val = "Unknown" if ("restecg" in d and pd.isna(d.get("restecg"))) else d.get("restecg")
        restecg = st.selectbox(
            "Resting ECG Result",
            restecg_opts,
            index=_idx(restecg_opts, restecg_val, 0),
            key=f"{key_prefix}_restecg",
        )

    with col2:
        thalch = st.number_input(
            "Maximum Heart Rate Achieved (bpm)",
            min_value=50,
            max_value=230,
            value=int(_num_default("thalch", 150, 50, 230)),
            key=f"{key_prefix}_thalch",
        )
        exang_map = {"False": "No", "True": "Yes"}
        exang_opts = ["No", "Yes", "Unknown"]
        exang_default = exang_map.get(str(d.get("exang")), "Unknown" if "exang" in d and pd.isna(d.get("exang")) else "No")
        exang_choice = st.selectbox(
            "Exercise Induced Angina",
            exang_opts,
            index=_idx(exang_opts, exang_default, 0),
            key=f"{key_prefix}_exang",
        )
        oldpeak = st.number_input(
            "ST Depression Induced by Exercise (oldpeak)",
            min_value=-3.0,
            max_value=10.0,
            value=_num_default("oldpeak", 1.0, -3.0, 10.0),
            step=0.1,
            key=f"{key_prefix}_oldpeak",
        )
        slope_opts = ["upsloping", "flat", "downsloping", "Unknown"]
        slope_val = "Unknown" if ("slope" in d and pd.isna(d.get("slope"))) else d.get("slope")
        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            slope_opts,
            index=_idx(slope_opts, slope_val, 0),
            key=f"{key_prefix}_slope",
        )
        ca_opts = ["0", "1", "2", "3", "Unknown"]
        ca_raw = d.get("ca")
        if "ca" in d and pd.isna(ca_raw):
            ca_default = "Unknown"
        elif ca_raw is not None and not pd.isna(ca_raw):
            ca_default = str(int(round(float(ca_raw))))
        else:
            ca_default = "0"
        ca_choice = st.selectbox(
            "Major Vessels Colored by Fluoroscopy (ca)",
            ca_opts,
            index=_idx(ca_opts, ca_default, 0),
            key=f"{key_prefix}_ca",
        )
        thal_opts = ["normal", "fixed defect", "reversable defect", "Unknown"]
        thal_val = "Unknown" if ("thal" in d and pd.isna(d.get("thal"))) else d.get("thal")
        thal = st.selectbox(
            "Thalassemia (thal)",
            thal_opts,
            index=_idx(thal_opts, thal_val, 0),
            key=f"{key_prefix}_thal",
        )

    return {
        "age": float(age),
        "sex": sex,
        "cp": cp,
        "trestbps": float(trestbps),
        "chol": float(chol),
        "fbs": np.nan if fbs_choice == "Unknown" else ("True" if fbs_choice.startswith("Yes") else "False"),
        "restecg": np.nan if restecg == "Unknown" else restecg,
        "thalch": float(thalch),
        "exang": np.nan if exang_choice == "Unknown" else ("True" if exang_choice == "Yes" else "False"),
        "oldpeak": float(oldpeak),
        "slope": np.nan if slope == "Unknown" else slope,
        "ca": np.nan if ca_choice == "Unknown" else float(ca_choice),
        "thal": np.nan if thal == "Unknown" else thal,
    }


try:
    pipeline = load_pipeline()
    metadata = load_metadata()

    if metadata and "metrics" in metadata:
        metrics = metadata["metrics"]
        with st.sidebar:
            st.header("Model Validation Summary")
            st.caption(metadata.get("model_type", "Trained Pipeline"))
            st.metric("Test Accuracy", f"{metrics['test_accuracy']:.1%}")
            st.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.3f}")
            st.metric("Test Recall (Sensitivity)", f"{metrics['test_recall']:.1%}")
            st.metric("Test Precision", f"{metrics['test_precision']:.1%}")
            st.caption(
                f"Trained on {metadata.get('train_samples', '?')} unique patients; "
                f"evaluated on {metadata.get('test_samples', '?')} held-out test patients."
            )

    tab_upload, tab_manual = st.tabs(["Upload Report (CSV / Image)", "Manual Clinical Entry"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Upload a patient report file (.csv, .png, .jpg, .jpeg, .webp, .bmp)",
            type=["csv", "png", "jpg", "jpeg", "webp", "bmp"],
        )

        if uploaded_file is not None:
            file_ext = Path(uploaded_file.name).suffix.lower()

            if file_ext == ".csv":
                raw_df = pd.read_csv(uploaded_file)
                if raw_df.empty:
                    st.warning("The uploaded CSV file has no rows.")
                else:
                    normalized_df, matched_cols, missing_cols = parse_csv_report(raw_df)
                    st.subheader("Extracted CSV Content")
                    st.caption(
                        f"Loaded **{len(raw_df)}** record(s). Matched **{len(matched_cols)}** of "
                        f"{len(FEATURE_COLUMNS)} model features."
                    )

                    with st.expander("Column Mapping & Extracted Features", expanded=False):
                        if matched_cols:
                            st.write("Mapped columns:", matched_cols)
                        if missing_cols:
                            st.info(
                                "Columns not found in CSV (automatically imputed during analysis): "
                                + ", ".join(missing_cols)
                            )
                        st.dataframe(normalized_df, use_container_width=True)

                    if not matched_cols:
                        st.error(
                            "Could not recognize any clinical columns in this CSV. "
                            "Expected columns such as age, sex, cp, trestbps, chol, fbs, restecg, "
                            "thalch, exang, oldpeak, slope, ca, thal."
                        )
                    else:
                        preds, probs = predict_dataframe(pipeline, normalized_df)
                        analyses = [
                            analyze_patient_risk(row, float(prob))
                            for row, prob in zip(normalized_df.to_dict(orient="records"), probs)
                        ]

                        high_count = sum(1 for a in analyses if a["risk_tier"] == "High Risk")
                        mod_count = sum(1 for a in analyses if a["risk_tier"] == "Moderate Risk")
                        low_count = sum(1 for a in analyses if a["risk_tier"] == "Low Risk")

                        st.subheader("Batch Risk Analysis Summary")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total Patients", len(normalized_df))
                        m2.metric("High Risk", high_count)
                        m3.metric("Moderate Risk", mod_count)
                        m4.metric("Low Risk", low_count)

                        results_df = normalized_df.copy()
                        results_df.insert(0, "Risk Tier", [a["risk_tier"] for a in analyses])
                        results_df.insert(1, "Risk Probability", [round(float(p), 4) for p in probs])
                        results_df.insert(2, "Predicted Disease", [int(p) for p in preds])
                        results_df["Key Risk Factors"] = [
                            "; ".join(a["risk_factors"]) if a["risk_factors"] else "None flagged"
                            for a in analyses
                        ]

                        st.dataframe(results_df, use_container_width=True)

                        tier_counts = pd.Series(
                            {"High Risk": high_count, "Moderate Risk": mod_count, "Low Risk": low_count}
                        )
                        st.bar_chart(tier_counts)

                        st.download_button(
                            label="Download Analyzed Report (CSV)",
                            data=results_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"analyzed_{Path(uploaded_file.name).stem}.csv",
                            mime="text/csv",
                        )

                        if len(normalized_df) == 1:
                            render_patient_analysis(
                                normalized_df.iloc[0].to_dict(), int(preds[0]), float(probs[0])
                            )
                        else:
                            selected_idx = st.selectbox(
                                "Inspect Detailed Analysis for Patient Row",
                                options=list(range(len(normalized_df))),
                                format_func=lambda idx: (
                                    f"Row {idx + 1} — {analyses[idx]['risk_tier']} ({probs[idx]:.1%})"
                                ),
                            )
                            render_patient_analysis(
                                normalized_df.iloc[selected_idx].to_dict(),
                                int(preds[selected_idx]),
                                float(probs[selected_idx]),
                            )

            else:
                image_bytes = uploaded_file.getvalue()
                img_col, text_col = st.columns([1, 1])
                with img_col:
                    st.subheader("Uploaded Report Image")
                    st.image(image_bytes, use_container_width=True)

                ocr_text, extracted_dict, extracted_fields = cached_image_extraction(image_bytes)

                with text_col:
                    st.subheader("Extracted Report Content (OCR)")
                    st.caption(
                        f"Extracted **{len(extracted_fields)}** of {len(FEATURE_COLUMNS)} clinical fields."
                    )
                    st.text_area(
                        "Recognized Text",
                        value=ocr_text or "No readable text detected in the image.",
                        height=240,
                        disabled=True,
                    )

                if not extracted_fields:
                    st.warning(
                        "No structured heart-disease metrics were matched from the image text. "
                        "You can enter or correct the values below and run the analysis."
                    )

                st.subheader("Verify / Adjust Extracted Metrics")
                img_key = f"ocr_{hashlib.md5(image_bytes).hexdigest()[:8]}"
                reviewed_dict = render_manual_inputs(defaults=extracted_dict, key_prefix=img_key)
                patient_df = pd.DataFrame([reviewed_dict])[FEATURE_COLUMNS]
                pred, prob = predict_dataframe(pipeline, patient_df)
                render_patient_analysis(reviewed_dict, int(pred[0]), float(prob[0]))

    with tab_manual:
        manual_dict = render_manual_inputs(defaults=None, key_prefix="manual")
        if st.button("Run Diagnostic Check", use_container_width=True):
            patient_df = pd.DataFrame([manual_dict])[FEATURE_COLUMNS]
            pred, prob = predict_dataframe(pipeline, patient_df)
            render_patient_analysis(manual_dict, int(pred[0]), float(prob[0]))

except FileNotFoundError:
    st.error(
        "Model pipeline 'heart_disease_pipeline.pkl' not found. "
        "Run `python train.py` first to train and export the model."
    )
except Exception as exc:
    st.error("An error occurred while running the diagnostic application.")
    st.exception(exc)
