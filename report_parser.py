"""Report extraction, normalization, and clinical risk analysis helpers.

Supports CSV reports (with flexible clinical column aliases) and medical report
images (via RapidOCR + structured regex extraction) mapped onto the 13 features
expected by heart_disease_pipeline.pkl.
"""

from __future__ import annotations

import io
import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalch",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

COLUMN_ALIASES: dict[str, str] = {
    "age": "age",
    "patient_age": "age",
    "sex": "sex",
    "gender": "sex",
    "cp": "cp",
    "chest_pain": "cp",
    "chest_pain_type": "cp",
    "cp_type": "cp",
    "trestbps": "trestbps",
    "resting_blood_pressure": "trestbps",
    "resting_bp": "trestbps",
    "blood_pressure": "trestbps",
    "bp": "trestbps",
    "systolic_bp": "trestbps",
    "sbp": "trestbps",
    "chol": "chol",
    "cholestoral": "chol",
    "cholesterol": "chol",
    "serum_cholesterol": "chol",
    "serum_cholestoral": "chol",
    "total_cholesterol": "chol",
    "fbs": "fbs",
    "fasting_blood_sugar": "fbs",
    "fasting_glucose": "fbs",
    "blood_sugar": "fbs",
    "restecg": "restecg",
    "rest_ecg": "restecg",
    "resting_ecg": "restecg",
    "ecg": "restecg",
    "thalch": "thalch",
    "thalach": "thalch",
    "max_heart_rate": "thalch",
    "maximum_heart_rate": "thalch",
    "max_hr": "thalch",
    "heart_rate": "thalch",
    "exang": "exang",
    "exercise_induced_angina": "exang",
    "exercise_angina": "exang",
    "angina": "exang",
    "oldpeak": "oldpeak",
    "old_peak": "oldpeak",
    "st_depression": "oldpeak",
    "slope": "slope",
    "st_slope": "slope",
    "ca": "ca",
    "vessels_colored_by_flourosopy": "ca",
    "vessels_colored_by_fluoroscopy": "ca",
    "major_vessels": "ca",
    "fluoroscopy": "ca",
    "thal": "thal",
    "thalassemia": "thal",
}


def _clean_col_name(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def _normalize_numeric(val: Any, zero_is_missing: bool = False) -> float:
    if pd.isna(val):
        return np.nan
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"nan", "na", "n/a", "none", "unknown", "-", "--"}:
            return np.nan
        # Handle blood pressure like "145/90 mmHg" -> take systolic
        bp_match = re.search(r"(-?\d+(?:\.\d+)?)\s*/\s*\d+", s)
        if bp_match:
            num = float(bp_match.group(1))
        else:
            num_match = re.search(r"-?\d+(?:\.\d+)?", s)
            if not num_match:
                return np.nan
            num = float(num_match.group(0))
    else:
        num = float(val)
    if zero_is_missing and num == 0:
        return np.nan
    return num


def _normalize_sex(val: Any) -> object:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"m", "male", "man"}:
        return "Male"
    if s in {"f", "female", "woman"}:
        return "Female"
    return np.nan


def _normalize_cp(val: Any) -> object:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if "atypical" in s:
        return "atypical angina"
    if "typical" in s:
        return "typical angina"
    if "non-anginal" in s or "non anginal" in s or "nonanginal" in s:
        return "non-anginal"
    if "asymptomatic" in s:
        return "asymptomatic"
    return np.nan


def _normalize_fbs(val: Any) -> object:
    if pd.isna(val):
        return np.nan
    if isinstance(val, (bool, np.bool_)):
        return "True" if val else "False"
    s = str(val).strip().lower()
    if s in {"true", "yes", "y", "1", "high", "elevated", ">120", "> 120"}:
        return "True"
    if s in {"false", "no", "n", "0", "normal", "<=120", "<= 120", "<120"}:
        return "False"
    if "greater than" in s or "> 120" in s or ">120" in s:
        return "True"
    if "lower than" in s or "<= 120" in s or "< 120" in s:
        return "False"
    num_match = re.search(r"\d+(?:\.\d+)?", s)
    if num_match:
        return "True" if float(num_match.group(0)) > 120 else "False"
    return np.nan


def _normalize_restecg(val: Any) -> object:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if "normal" in s:
        return "normal"
    if "st-t" in s or "stt" in s or "st_t" in s or "wave abnormality" in s or "st abnormality" in s:
        return "st-t abnormality"
    if "hypertrophy" in s or "lvh" in s:
        return "lv hypertrophy"
    return np.nan


def _normalize_exang(val: Any) -> object:
    if pd.isna(val):
        return np.nan
    if isinstance(val, (bool, np.bool_)):
        return "True" if val else "False"
    s = str(val).strip().lower()
    if s in {"true", "yes", "y", "1", "present", "positive"}:
        return "True"
    if s in {"false", "no", "n", "0", "absent", "negative", "none"}:
        return "False"
    return np.nan


def _normalize_slope(val: Any) -> object:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if "upslop" in s or s == "up":
        return "upsloping"
    if "flat" in s:
        return "flat"
    if "downslop" in s or s == "down":
        return "downsloping"
    return np.nan


def _normalize_ca(val: Any) -> float:
    if pd.isna(val):
        return np.nan
    word_map = {"zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 3.0}
    s = str(val).strip().lower()
    if s in word_map:
        return word_map[s]
    num = _normalize_numeric(val)
    if pd.isna(num):
        return np.nan
    return float(min(max(round(num), 0), 3))


def _normalize_thal(val: Any) -> object:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if "normal" in s:
        return "normal"
    if "fixed" in s:
        return "fixed defect"
    if "revers" in s:
        return "reversable defect"
    return np.nan


def normalize_feature_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single patient dictionary into model-ready feature types."""
    return {
        "age": _normalize_numeric(raw.get("age")),
        "sex": _normalize_sex(raw.get("sex")),
        "cp": _normalize_cp(raw.get("cp")),
        "trestbps": _normalize_numeric(raw.get("trestbps"), zero_is_missing=True),
        "chol": _normalize_numeric(raw.get("chol"), zero_is_missing=True),
        "fbs": _normalize_fbs(raw.get("fbs")),
        "restecg": _normalize_restecg(raw.get("restecg")),
        "thalch": _normalize_numeric(raw.get("thalch"), zero_is_missing=True),
        "exang": _normalize_exang(raw.get("exang")),
        "oldpeak": _normalize_numeric(raw.get("oldpeak")),
        "slope": _normalize_slope(raw.get("slope")),
        "ca": _normalize_ca(raw.get("ca")),
        "thal": _normalize_thal(raw.get("thal")),
    }


def parse_csv_report(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Map an arbitrary CSV DataFrame onto the 13 clinical features."""
    matched_columns: dict[str, str] = {}
    mapped_raw = pd.DataFrame(index=raw_df.index)

    for col in raw_df.columns:
        cleaned = _clean_col_name(col)
        target = COLUMN_ALIASES.get(cleaned)
        if target and target not in matched_columns.values():
            matched_columns[str(col)] = target
            mapped_raw[target] = raw_df[col]

    missing_features = [f for f in FEATURE_COLUMNS if f not in mapped_raw.columns]
    for f in missing_features:
        mapped_raw[f] = np.nan

    normalized_rows = [
        normalize_feature_row(row) for row in mapped_raw[FEATURE_COLUMNS].to_dict(orient="records")
    ]
    normalized_df = pd.DataFrame(normalized_rows, columns=FEATURE_COLUMNS)
    return normalized_df, matched_columns, missing_features


@lru_cache(maxsize=1)
def _get_ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def extract_text_from_image(image_source: bytes | Image.Image) -> str:
    """Run local RapidOCR on an uploaded medical report image and reconstruct reading lines."""
    if isinstance(image_source, Image.Image):
        img = image_source.convert("RGB")
    else:
        img = Image.open(io.BytesIO(image_source)).convert("RGB")

    img_array = np.array(img)
    ocr = _get_ocr_engine()
    result, _ = ocr(img_array)
    if not result:
        return ""

    # Sort bounding boxes top-to-bottom, grouping boxes on roughly the same horizontal line
    items = []
    for box, text, _score in result:
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        y_center = sum(ys) / len(ys)
        height = max(ys) - min(ys)
        items.append((y_center, min(xs), height, text.strip()))

    items.sort(key=lambda item: (item[0], item[1]))
    lines: list[list[tuple[float, str]]] = []
    current_y: float | None = None
    line_tol = 14.0

    for y_center, x_min, height, text in items:
        if not text:
            continue
        tol = max(line_tol, height * 0.65)
        if current_y is None or abs(y_center - current_y) > tol:
            lines.append([(x_min, text)])
            current_y = y_center
        else:
            lines[-1].append((x_min, text))

    reconstructed = []
    for line in lines:
        line.sort(key=lambda pair: pair[0])
        reconstructed.append("  ".join(part for _, part in line))
    return "\n".join(reconstructed)


def parse_report_text(text: str) -> tuple[dict[str, Any], list[str]]:
    """Extract structured clinical features from OCR text using pattern matching."""
    extracted: dict[str, Any] = {col: np.nan for col in FEATURE_COLUMNS}
    if not text or not text.strip():
        return extracted, []

    opt_paren = r"(?:\s*\([^)]*\))?"
    patterns: dict[str, list[str]] = {
        "age": [
            rf"(?:patient\s*)?age{opt_paren}\s*[:=\-]?\s*(\d{{1,3}})\b",
            r"\b(\d{2})\s*(?:yrs?|years?\s*old|y/o)\b",
        ],
        "sex": [
            rf"(?:sex|gender){opt_paren}\s*[:=\-]?\s*(male|female|m|f)\b",
            r"\b(male|female)\b",
        ],
        "trestbps": [
            rf"(?:resting\s*(?:blood\s*pressure|bp)|trestbps|systolic\s*bp|blood\s*pressure|bp){opt_paren}\s*[:=\-]?\s*(\d{{2,3}}(?:\s*/\s*\d{{2,3}})?)",
        ],
        "chol": [
            rf"(?:serum\s*cholest[eo]r[ao]l|total\s*cholesterol|cholest[eo]r[ao]l|chol){opt_paren}\s*[:=\-]?\s*(\d{{2,3}}(?:\.\d+)?)",
        ],
        "fbs": [
            rf"(?:fasting\s*(?:blood\s*sugar|glucose)|fbs){opt_paren}\s*[:=\-]?\s*([^\n\r,;]+)",
        ],
        "restecg": [
            rf"(?:resting\s*ecg|rest\s*ecg|restecg|ecg\s*result){opt_paren}\s*[:=\-]?\s*([^\n\r,;]+)",
        ],
        "thalch": [
            rf"(?:max(?:imum)?\s*heart\s*rate(?:\s*achieved)?|max\s*hr|thalach|thalch|heart\s*rate){opt_paren}\s*[:=\-]?\s*(\d{{2,3}})",
        ],
        "exang": [
            rf"(?:exercise[\s\-]*induced\s*angina|exercise\s*angina|exang){opt_paren}\s*[:=\-]?\s*(yes|no|true|false|present|absent|positive|negative)",
        ],
        "oldpeak": [
            rf"(?:st\s*depression(?:\s*induced\s*by\s*exercise)?|old\s*peak|oldpeak){opt_paren}\s*[:=\-]?\s*(-?\d+(?:\.\d+)?)",
        ],
        "slope": [
            rf"(?:(?:peak\s*exercise\s*)?st\s*slope|slope(?:\s*of\s*peak\s*exercise\s*st\s*segment)?){opt_paren}\s*[:=\-]?\s*(upsloping|flat|downsloping|up|down)",
        ],
        "ca": [
            rf"(?:major\s*vessels(?:\s*colored\s*by\s*fl[ou]+roscopy)?|vessels\s*colored|fluoroscopy|ca){opt_paren}\s*[:=\-]?\s*([0-3]|zero|one|two|three)\b",
        ],
        "thal": [
            rf"(?:thalassemia|thal){opt_paren}\s*[:=\-]?\s*(normal|fixed\s*defect|revers[ai]ble\s*defect)",
        ],
        "cp": [
            rf"(?:chest\s*pain(?:\s*type)?|cp){opt_paren}\s*[:=\-]?\s*(typical\s*angina|atypical\s*angina|non[\s\-]*anginal(?:\s*pain)?|asymptomatic)",
        ],
    }

    raw_hits: dict[str, Any] = {}
    for field, regex_list in patterns.items():
        for pat in regex_list:
            match = re.search(pat, text, flags=re.IGNORECASE)
            if match:
                raw_hits[field] = match.group(1).strip()
                break

    # Fallback keyword checks if field labels were omitted in OCR text
    if "cp" not in raw_hits:
        cp_kw = re.search(
            r"\b(typical\s*angina|atypical\s*angina|non[\s\-]*anginal(?:\s*pain)?|asymptomatic)\b",
            text,
            flags=re.IGNORECASE,
        )
        if cp_kw:
            raw_hits["cp"] = cp_kw.group(1)

    if "thal" not in raw_hits:
        thal_kw = re.search(r"\b(fixed\s*defect|revers[ai]ble\s*defect)\b", text, flags=re.IGNORECASE)
        if thal_kw:
            raw_hits["thal"] = thal_kw.group(1)

    if "restecg" not in raw_hits:
        ecg_kw = re.search(
            r"\b(st-t\s*(?:wave\s*)?abnormality|lv\s*hypertrophy|left\s*ventricular\s*hypertrophy)\b",
            text,
            flags=re.IGNORECASE,
        )
        if ecg_kw:
            raw_hits["restecg"] = ecg_kw.group(1)

    normalized = normalize_feature_row(raw_hits)
    extracted_fields = [k for k, v in normalized.items() if pd.notna(v)]
    return normalized, extracted_fields


def analyze_patient_risk(row: dict[str, Any] | pd.Series, probability: float) -> dict[str, Any]:
    """Build clinical risk breakdown and missingness notes for a patient record."""
    if probability >= 0.50:
        risk_tier = "High Risk"
    elif probability >= 0.35:
        risk_tier = "Moderate Risk"
    else:
        risk_tier = "Low Risk"

    risk_factors: list[str] = []
    favorable_factors: list[str] = []
    imputed_fields: list[str] = []

    for col in FEATURE_COLUMNS:
        if pd.isna(row.get(col)):
            imputed_fields.append(col)

    age = row.get("age")
    if pd.notna(age) and float(age) >= 55:
        risk_factors.append(f"Age {int(float(age))} yrs (>= 55)")

    trestbps = row.get("trestbps")
    if pd.notna(trestbps):
        bp_val = float(trestbps)
        if bp_val >= 140:
            risk_factors.append(f"Elevated resting BP ({bp_val:.0f} mm Hg)")
        elif bp_val < 120:
            favorable_factors.append(f"Normal resting BP ({bp_val:.0f} mm Hg)")

    chol = row.get("chol")
    if pd.notna(chol):
        chol_val = float(chol)
        if chol_val >= 240:
            risk_factors.append(f"High cholesterol ({chol_val:.0f} mg/dl)")
        elif chol_val < 200:
            favorable_factors.append(f"Desirable cholesterol ({chol_val:.0f} mg/dl)")

    if row.get("fbs") == "True":
        risk_factors.append("Fasting blood sugar > 120 mg/dl")

    cp = row.get("cp")
    if cp == "asymptomatic":
        risk_factors.append("Asymptomatic chest pain profile (strongly linked to silent CAD)")
    elif cp in {"atypical angina", "non-anginal"}:
        favorable_factors.append(f"Chest pain type: {cp}")

    thalch = row.get("thalch")
    if pd.notna(thalch):
        hr_val = float(thalch)
        if hr_val < 120:
            risk_factors.append(f"Low peak heart rate ({hr_val:.0f} bpm)")
        elif hr_val >= 150:
            favorable_factors.append(f"Strong peak heart rate ({hr_val:.0f} bpm)")

    if row.get("exang") == "True":
        risk_factors.append("Exercise-induced angina present")
    elif row.get("exang") == "False":
        favorable_factors.append("No exercise-induced angina")

    oldpeak = row.get("oldpeak")
    if pd.notna(oldpeak):
        op_val = float(oldpeak)
        if op_val >= 1.5:
            risk_factors.append(f"Significant ST depression (oldpeak {op_val:.1f})")
        elif op_val <= 0.5:
            favorable_factors.append(f"Minimal ST depression (oldpeak {op_val:.1f})")

    if row.get("slope") in {"flat", "downsloping"}:
        risk_factors.append(f"Abnormal ST slope ({row.get('slope')})")
    elif row.get("slope") == "upsloping":
        favorable_factors.append("Upsloping ST segment")

    ca = row.get("ca")
    if pd.notna(ca):
        ca_val = int(round(float(ca)))
        if ca_val >= 1:
            risk_factors.append(f"{ca_val} major vessel(s) colored by fluoroscopy")
        else:
            favorable_factors.append("0 major vessels colored by fluoroscopy")

    thal = row.get("thal")
    if thal in {"fixed defect", "reversable defect"}:
        risk_factors.append(f"Thalassemia defect ({thal})")
    elif thal == "normal":
        favorable_factors.append("Normal thalassemia scan")

    return {
        "risk_tier": risk_tier,
        "risk_factors": risk_factors,
        "favorable_factors": favorable_factors,
        "imputed_fields": imputed_fields,
    }
