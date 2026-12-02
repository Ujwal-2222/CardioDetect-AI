# ❤️ CardioDetect AI

### Intelligent Heart Disease Detection & Healthcare Analytics

An interactive machine-learning application for experimental heart disease classification, model evaluation, dataset analysis, and prediction workflows.

CardioDetect AI brings multiple machine-learning algorithms together in a unified dashboard, allowing users to prepare datasets, train models, compare performance, and explore predictions through an intuitive interface.

> **Academic Research Prototype — Not for Clinical Use**

---

## 📸 Application Screenshots

### 1. Project Overview
![CardioDetect AI Overview](ss/01-overview.png)

### 2. Dataset Inspection
![Dataset Inspection](ss/02-dataset-inspection.png)

### 3. Machine Learning Model Comparison
![Model Comparison](ss/03-model-comparison.png)

### 4. ROC Curve Analysis
![ROC Analysis](ss/04-roc-analysis.png)

### 5. Feature Importance Analysis
![Feature Importance](ss/05-feature-importance.png)

### 6. Prediction Input Interface
![Prediction Input](ss/06-prediction-input.png)

### 7. Prediction Result
![Prediction Result](ss/07-prediction-result.png)

### 8. About CardioDetect AI
![About CardioDetect AI](ss/08-about-cardiodetect.png)

### 9. Project Details
![Project Details](ss/09-about-cardiodetect-details.png)

---


## 🚀 Key Features

### User Authentication
- User registration and login.
- SQLite-based account management.
- Salted PBKDF2-HMAC-SHA256 password hashing.

### Dataset Management
- Upload custom CSV datasets.
- Select the target column.
- Inspect dataset quality.
- Handle missing values and duplicate records.
- Numeric feature scaling and categorical encoding.
- Stratified 80/20 training and testing split where possible.

### Machine Learning Models

Supports up to 11 algorithms, depending on installed packages:

| Category | Algorithms |
|---|---|
| Conventional ML | Logistic Regression, KNN, Decision Tree, Random Forest |
| Classification | SVM, Naive Bayes, Gradient Boosting, Extra Trees |
| Optional Boosting | XGBoost, LightGBM |
| Deep Learning | 1D CNN using TensorFlow/Keras |

Additional functionality:
- Optional Random Forest hyperparameter tuning using GridSearchCV.
- Model comparison using held-out test data.

### Model Evaluation & Explainability
- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- ROC-AUC
- ROC curve visualization
- Confusion matrices
- Permutation feature importance

### Prediction & Reporting
- Interactive prediction interface.
- Saved prediction history.
- CSV export.
- Downloadable PDF reports.

### User Interface
- Midnight Navy and Teal visual theme.
- Interactive dashboard.
- Dataset quality summaries.
- Model performance visualizations.
- Dedicated project information section.

---

## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Boosting Algorithms | XGBoost, LightGBM |
| Visualization | Matplotlib |
| Database | SQLite |
| PDF Reporting | ReportLab |
| Authentication | PBKDF2-HMAC-SHA256 |

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.12 recommended for this setup.
- Visual Studio Code.
- Git (optional).

### 1. Clone the repository

```bash
git clone https://github.com/Ujwal-2222/CardioDetect-AI.git
cd CardioDetect-AI
```

Alternatively, download the repository as a ZIP and extract it.

### 2. Create a virtual environment

For Windows PowerShell:

```powershell
py -3.12 -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install core dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Install optional dependencies

To enable XGBoost, LightGBM, and the TensorFlow-based 1D CNN:

```powershell
pip install -r requirements-optional.txt
```

These packages are optional. The conventional machine-learning workflow can run without them.

### 6. Run the application

```powershell
streamlit run app.py
```

The application will open in your browser.

Register an account or sign in, navigate to **Train models**, upload a labelled CSV dataset or use the synthetic demonstration dataset, select the target column, and start training.

---

## 📁 Project Structure

```text
CardioDetect-AI/
│
├── app.py
├── auth.py
├── ml_pipeline.py
│
├── requirements.txt
├── requirements-optional.txt
│
├── synthetic_demo_data_NOT_REAL_PATIENTS.csv
│
├── README.md
├── PROJECT_NOTES.md
├── .gitignore
│
└── ss/
    ├── 01-overview.png
    ├── 02-dataset-inspection.png
    ├── 03-model-comparison.png
    ├── 04-roc-analysis.png
    ├── 05-feature-importance.png
    ├── 06-prediction-input.png
    ├── 07-prediction-result.png
    ├── 08-about-cardiodetect.png
    └── 09-about-cardiodetect-details.png
```

---

## 📊 Dataset Requirements

The application supports labelled CSV datasets.

- Each row should represent one record.
- One column must contain the target label.
- Target values should represent 0 = no disease and 1 = disease.
- Numeric and categorical input features are supported.
- Numeric UCI-style target labels are also converted according to the application's target-handling logic.

**Data privacy:** Do not upload patient names, phone numbers, addresses, or other personally identifiable information.

The dataset should have a clear data dictionary and a well-defined target variable.

---

## 🧪 Synthetic Demonstration Dataset

CardioDetect AI includes a synthetic demonstration dataset so users can explore the application's workflow without requiring real patient records.

**Important:** This dataset does not contain real clinical observations. Its model scores demonstrate application functionality only. They must not be interpreted or reported as evidence of real-world medical accuracy.

---

## ⚠️ Limitations & Responsible Use

- This project is an academic and educational prototype.
- It has not been clinically validated or externally tested.
- Model performance depends on dataset quality, sample size, class balance, and preprocessing.
- A positive or negative prediction is not a medical diagnosis.
- Predictions must never be used to make treatment decisions.
- Real-world healthcare deployment would require representative clinical data, independent validation, privacy and security assessments, and qualified medical oversight.

**CardioDetect AI is not a medical device.**

---

## 👨‍💻 Author

**Aakanti Ujwal Kumar**

Project: CardioDetect AI — Heart Disease Detection Using Machine Learning

---

## 📄 License

No license has currently been specified for this repository. All rights are reserved by the repository owner unless a license is added.
