# AI-Based-Loan-Approval
# AI-Based Loan Approval System

**Skillario Project** — A decision-support system for financial loan applications using machine learning classification.

## Problem Statement

Manual loan approval processes are slow and prone to inconsistency. This system predicts loan approval outcomes based on applicant financial data, enabling faster and more consistent decision-making.

## Features

- **Data Cleaning & Preprocessing**: Handles missing values, outliers, categorical encoding, and scaling
- **Feature Engineering**: Derived features (TotalIncome, EMI ratio, Income-to-Loan ratio)
- **Feature Selection**: ANOVA F-statistic and mutual information for optimal feature subset
- **Multiple Classification Models**: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, KNN, SVM
- **Hyperparameter Optimization**: GridSearchCV for model tuning
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
- **Factor Analysis**: Identifies key drivers of approval decisions for explainability

## Project Structure

```
loan_approval_system/
├── config.py              # Configuration
├── data_loader.py         # Data loading & validation
├── preprocessing.py       # Cleaning, encoding, scaling
├── feature_engineering.py # Feature creation & selection
├── models.py              # Classification models & optimization
├── evaluation.py          # Metrics & reporting
├── factor_analysis.py     # Decision-support insights
├── main.py                # Main pipeline
├── download_data.py       # Kaggle dataset download
├── create_sample_data.py  # Synthetic data for testing
├── Loan_Approval_Prediction.ipynb
├── requirements.txt
├── data/
│   └── raw/               # train.csv, test.csv
├── models/                # Saved models
└── reports/               # Factor analysis reports
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Get the Dataset

**Option A — Kaggle API** (requires [Kaggle account](https://www.kaggle.com) and API token):

```bash
python download_data.py
```

**Option B — Manual Download**:
- Download from [Kaggle: Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
- Place `train.csv` and `test.csv` in `data/raw/`

**Option C — Sample Data** (for quick testing):

```bash
python create_sample_data.py
```

### 3. Run the Pipeline

```bash
python main.py
```

### 4. Make Predictions

```bash
python predict.py
```

### 5. Jupyter Notebook

Open `Loan_Approval_Prediction.ipynb` for interactive analysis and EDA.

## Dataset Schema

| Column           | Type    | Description                    |
|------------------|---------|--------------------------------|
| Loan_ID          | object  | Unique identifier              |
| Gender           | object  | Male/Female                    |
| Married          | object  | Yes/No                         |
| Dependents       | object  | 0, 1, 2, 3+                    |
| Education        | object  | Graduate/Not Graduate          |
| Self_Employed    | object  | Yes/No                         |
| ApplicantIncome  | int     | Applicant income               |
| CoapplicantIncome| float   | Co-applicant income            |
| LoanAmount       | int     | Loan amount (thousands)        |
| Loan_Amount_Term | int     | Term in months                 |
| Credit_History   | float   | 0/1 (meets guidelines)        |
| Property_Area    | object  | Urban/Semiurban/Rural         |
| Loan_Status      | object  | Y/N (target)                  |

## AI Techniques Used

- **Classification**: Binary classification (Approved/Rejected)
- **Feature Selection**: ANOVA F-test, Mutual Information, Random Forest importance
- **Model Evaluation**: Cross-validation, ROC curves, classification metrics

## Outcome

Ability to design decision-support systems for financial applications with:
- Automated loan approval predictions
- Interpretable factor analysis for compliance and auditing
- Optimized models ready for deployment

---

*Skillario AI Intern Project*
