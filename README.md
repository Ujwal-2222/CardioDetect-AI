# CardioDetect AI – Heart Disease Detection Using Machine Learning

A Streamlit academic prototype implementing a tabular heart-disease classification workflow.

## Features
- Account registration and sign-in (SQLite, salted PBKDF2 password hashes)
- CSV upload and target-column selection
- Duplicate removal, missing-value imputation, numeric scaling and categorical encoding
- Stratified 80/20 train/test split
- Logistic Regression, KNN, Decision Tree, Random Forest, SVM, Naive Bayes, Gradient Boosting and Extra Trees
- XGBoost and LightGBM when installed
- 1D CNN using TensorFlow/Keras
- Optional Random Forest GridSearchCV
- Accuracy, precision, recall, F1-score, specificity (true-negative rate), ROC-AUC, ROC curves, confusion matrices and permutation feature importance
- Patient prediction form, prediction history, CSV exports and downloadable PDF report
- Dark Midnight Navy + Teal interface, dataset quality summary and model-performance visualizations

## Setup (Windows PowerShell)
1. Install Python 3.12 (recommended for this setup) or a compatible Python version.
2. Open this project folder in VS Code.
3. Open Terminal > New Terminal.
4. Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
# Optional: install XGBoost, LightGBM and TensorFlow (1D CNN)
pip install -r requirements-optional.txt

TensorFlow and the boosting libraries can take time to install. If TensorFlow installation fails on your machine, remove its line from `requirements.txt` and install the remaining packages; all conventional ML models still work, but the CNN will be unavailable.

6. Start the application:

```powershell
streamlit run app.py
```

The browser opens the app. Create an account, sign in, go to **Train models**, upload your dataset, select the label column and train.

## Dataset format
- One row per patient/record.
- One column must be the target label.
- Target should encode 0 = no disease and 1 = disease. The code also converts numeric UCI-style labels where 0 = absent and values above 0 = present.
- Other columns are used as input features. Numeric and categorical columns are both supported.
- Do not include patient names, phone numbers, addresses or other personally identifying information.
- The dataset used for training must have a clear data dictionary and a known target definition.

## Synthetic demo dataset
The app can generate a synthetic dataset to demonstrate the workflow without downloading data. It is **not real clinical data** and its scores are not evidence of medical performance. Do not use it in your report as a real dataset or claim its accuracy represents real-world performance.

## Important project/documentation notes
The PDF title mentions CNN, while the body describes tabular clinical data and multiple conventional ML classifiers. This implementation includes a 1D CNN over the preprocessed tabular feature vector alongside the classifiers. CNN results are shown only if TensorFlow is installed and training succeeds.

The document mentions a `QuantumPatternFeature` and a Kaggle "Heart detection Quantum Dataset" but does not provide a downloadable dataset, feature definition, schema or data dictionary. This app does not invent that feature. If the supplied dataset contains it, it is treated as an ordinary feature column. Confirm the actual dataset and column meaning with your guide.

## Limitations and safety
This is an educational demonstration, not a medical device. It has not been clinically validated, calibrated or externally tested. A positive or negative output is not a diagnosis and must not guide treatment. Real-world use would require clinical validation, representative data, privacy/security review and qualified medical oversight.
