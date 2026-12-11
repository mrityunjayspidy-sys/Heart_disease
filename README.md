# Heart Disease Diagnostic Assistant

A Streamlit web application for predicting heart disease risk using a tuned scikit-learn ensemble pipeline. Supports batch CSV clinical reports, local OCR extraction from medical report images, and manual clinical feature entry.

> **Disclaimer:** For clinical decision support demonstration only; not a substitute for professional medical diagnosis.

## Features

- **CSV Report Upload:** Automatically maps flexible clinical column aliases (such as `resting_blood_pressure`, `cholestoral`, `thalach`, `st_depression`) to the 13 expected model features, handles missing columns via pipeline imputation, summarizes risk tiers (`High Risk`, `Moderate Risk`, `Low Risk`), and exports analyzed results as CSV.
- **Medical Report Image Upload (OCR):** Runs local OCR via `rapidocr-onnxruntime` (`RapidOCR`) to extract clinical metrics from `.png`, `.jpg`, `.jpeg`, `.webp`, and `.bmp` images, with an editable review form before inference.
- **Manual Clinical Entry:** Interactive form for entering patient metrics and viewing predicted probability, risk tier, key risk factors, favorable findings, and imputed fields.
- **Validation Summary Sidebar:** Displays held-out test metrics loaded from `model_metadata.json`.

## Model & Dataset

- **Dataset:** `heart_disease_uci.csv` — deduplicated to **918** unique patients across 4 medical centers (Cleveland, Hungary, Switzerland, VA Long Beach), split 80/20 stratified (**734** train / **184** test). Impossible zero values in `trestbps` and `chol` are treated as missing.
- **Preprocessing (`ColumnTransformer`):**
  - **Numeric (`age`, `trestbps`, `chol`, `thalch`, `oldpeak`, `ca`):** `KNNImputer(n_neighbors=7)` + `StandardScaler`
  - **Categorical (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal`):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
- **Ensemble Classifier:** Soft-voting `VotingClassifier` (`weights=[1, 1, 2, 2]`) combining GridSearchCV-tuned:
  - `LogisticRegression` (`C=0.1`)
  - `SVC` (`C=0.5`, `gamma=0.03`, `probability=True`)
  - `RandomForestClassifier` (`n_estimators=300`, `max_depth=6`, `min_samples_leaf=3`)
  - `GradientBoostingClassifier` (`n_estimators=200`, `learning_rate=0.03`, `max_depth=2`, `subsample=0.8`)

### Evaluation Metrics (`model_metadata.json`)

| Split | Accuracy | ROC-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 5-Fold CV (Train) | 80.79% | 0.8817 | — | — | 0.8318 |
| Held-out Test (184) | 80.98% | 0.9040 | 80.73% | 86.27% | 0.8341 |

## Project Structure

- `app.py` — Streamlit web application
- `report_parser.py` — CSV normalization, RapidOCR text extraction, regex clinical parsing, and patient risk factor analysis
- `train.py` — Data cleaning, model benchmarking, hyperparameter tuning, and artifact export
- `heart_disease_pipeline.pkl` — Serialized preprocessing + soft-voting ensemble pipeline
- `model_metadata.json` — Tuned hyperparameters, CV/test metrics, and baseline model benchmarks
- `requirements.txt` — Python package dependencies
- `heart_disease_uci.csv` — Multi-center UCI Heart Disease dataset
- `HeartDiseaseTrain-Test.csv` — Additional UCI/Cleveland CSV (excluded from `train.py` due to overlap/duplicates)
- `heart_disease_upload.csv` & `heart_disease_test_cases.csv` — Sample CSV files for testing batch uploads

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. *(Optional)* Retrain the model and regenerate `heart_disease_pipeline.pkl` and `model_metadata.json`:
   ```bash
   python train.py
   ```
   > Note: The included `heart_disease_pipeline.pkl` was serialized with `scikit-learn 1.8.0`. If your local Python environment uses a different `scikit-learn` version, run `python train.py` before launching the app.

3. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```
