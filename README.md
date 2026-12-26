<div align="center">

# Heart Disease Classification

An interactive machine learning dashboard for exploring classification performance, model behaviour and decision thresholds.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)

[**Live Demo ↗**](https://heart-disease-prediction-one-gamma.vercel.app/) · [Dataset](https://doi.org/10.24432/C52P4X) · [Documentation](LAB.md)

</div>

---

## Overview

How does changing a classification threshold affect the number of missed cases and false alarms?

This project explores that question using three machine learning algorithms trained and evaluated on the UCI Cleveland Heart Disease dataset.

The interactive dashboard allows users to compare models, explore feature importance and investigate individual predictions without installing any software.

## Features

- Interactive machine learning dashboard
- Three classification algorithms
- Stratified 5-fold cross-validation
- Dynamic confusion matrix
- Adjustable decision thresholds
- ROC curve and AUC comparison
- Permutation-based feature importance
- Interactive prediction simulator
- Offline dashboard support

## Model Performance

Results from out-of-fold predictions using a decision threshold of 0.50.

| Model | Accuracy | Recall | Specificity | Precision | ROC AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **85.1%** | **81.3%** | **88.4%** | **85.6%** | **0.915** |
| Random Forest | 82.5% | 79.9% | 84.8% | 81.6% | 0.902 |
| K-Nearest Neighbours | 83.2% | 77.0% | 88.4% | 84.9% | 0.897 |

Logistic Regression achieved the highest accuracy and ROC AUC in this experiment.

## Interactive Dashboard

| Section | Functionality |
|---|---|
| Overview | Performance metrics and dynamic confusion matrix |
| Compare | Model comparison and interactive ROC curves |
| Features | Permutation-based feature importance |
| Simulator | Explore predictions using existing dataset records |
| Method | Evaluation methodology and limitations |

### Try an experiment

1. Open the [live dashboard](https://heart-disease-prediction-one-gamma.vercel.app/).
2. Select Logistic Regression.
3. Change the decision threshold from 0.50 to 0.30.
4. Observe how recall, specificity and classification errors change.

| Metric | Threshold 0.50 | Threshold 0.30 |
|---|---:|---:|
| Accuracy | 85.1% | 81.5% |
| Recall | 81.3% | 89.2% |
| False negatives | 26 | 15 |
| False positives | 19 | 41 |

Lowering the threshold identified 11 additional positive records while introducing 22 additional false positives.

This demonstrates why accuracy alone cannot capture every classification trade-off.

## Dataset

| Property | Details |
|---|---|
| Source | UCI Machine Learning Repository |
| Dataset | Cleveland Heart Disease |
| Records | 303 |
| Input features | 13 |
| Positive records | 139 |
| Negative records | 164 |
| Task | Binary classification |
| License | CC BY 4.0 |

The original diagnosis labels are converted into two classes.

- **0** — Negative
- **1–4** — Positive

## Machine Learning Pipeline

```mermaid
flowchart TD
    A[UCI Cleveland Dataset] --> B[Stratified 5-Fold Split]
    B --> C[Training Fold Preprocessing]
    C --> D[Logistic Regression]
    C --> E[Random Forest]
    C --> F[K-Nearest Neighbours]
    D --> G[Held-Out Predictions]
    E --> G
    F --> G
    G --> H[Performance Evaluation]
    H --> I[Interactive Dashboard]
```

### Preprocessing

- Median imputation for numerical features
- Most-frequent imputation for categorical features
- Standardisation of numerical features
- One-hot encoding of categorical features
- Independent preprocessing within each training fold to prevent data leakage

### Model Configuration

| Algorithm | Configuration |
|---|---|
| Logistic Regression | Maximum 2,000 iterations |
| Random Forest | 100 decision trees |
| K-Nearest Neighbours | 11 neighbours |

All models use identical cross-validation splits with a random seed of 43.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Numerical Computing | NumPy |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Vercel |
| Version Control | Git, GitHub |

## Project Structure

```text
heart-disease-prediction/
├── data/
│   └── processed.cleveland.data
├── advanced.py
├── train.py
├── lab-template.html
├── lab.html
├── dashboard.html
├── report.html
├── requirements.txt
├── LAB.md
├── README.md
└── .gitignore
```

## Getting Started

### Run without installation

Download the repository and open `lab.html` in your browser.

The dashboard contains precomputed model results and works offline.

### Rebuild the models locally

Run the following commands in Windows PowerShell.

**1. Clone the repository**

```powershell
git clone https://github.com/muhammadhuzaifa06/heart-disease-prediction.git
cd heart-disease-prediction
```

**2. Create a virtual environment**

```powershell
python -m venv .venv
```

**3. Install dependencies**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**4. Train and evaluate all three models**

```powershell
.\.venv\Scripts\python.exe advanced.py
```

**5. Launch the dashboard**

```powershell
Start-Process .\lab.html
```

The original single-model dashboard can also be regenerated using `train.py`.

## Limitations

- The dataset contains 303 historical records from a single site.
- Performance may differ across populations and datasets.
- Cross-validation does not establish clinical validity.
- Threshold selection requires independent evaluation.
- Feature importance describes model behaviour and does not establish causation.

> [!IMPORTANT]
> This project is intended for educational and research purposes only. It does not provide medical advice, clinical diagnosis or personalised health risk assessments.

## Future Improvements

- Additional classification algorithms
- Probability calibration analysis
- Precision-recall curves
- SHAP-based model explanations
- External dataset validation
- Automated testing and CI/CD

## Dataset Attribution

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
[Heart Disease](https://doi.org/10.24432/C52P4X).
UCI Machine Learning Repository.

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The processed Cleveland dataset is included unchanged. Binary labels, model predictions and evaluation metrics are derived from it.

---

<div align="center">

### Muhammad Huzaifa

B.Tech Computer Science Engineering · Artificial Intelligence & Machine Learning

[Portfolio](https://muhammadhuzaifa06.vercel.app/) · [GitHub](https://github.com/muhammadhuzaifa06) · [Live Project](https://heart-disease-prediction-one-gamma.vercel.app/)

</div>
