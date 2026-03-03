from pathlib import Path
import warnings
import subprocess
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
KAGGLE_DATASET = "altruistdelhite04/loan-prediction-problem-dataset"
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
TARGET_COLUMN = "Loan_Status"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
GRID_SEARCH_CV = 2
OPTIMIZE_MODELS = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
CATEGORICAL_COLUMNS = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
NUMERICAL_COLUMNS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
ID_COLUMN = "Loan_ID"


def load_loan_data(train_path=None, test_path=None):
    train_path = train_path or RAW_DATA_DIR / TRAIN_FILE
    test_path = test_path or RAW_DATA_DIR / TEST_FILE
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {train_path}. "
            "Please run 'python download_data.py' or place train.csv in data/raw/"
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if test_path.exists() else None
    return train_df, test_df


def validate_data(df, is_train=True):
    report = {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "valid": True,
        "warnings": []
    }
    expected_columns = [
        "Loan_ID", "Gender", "Married", "Dependents", "Education",
        "Self_Employed", "ApplicantIncome", "CoapplicantIncome",
        "LoanAmount", "Loan_Amount_Term", "Credit_History", "Property_Area"
    ]
    if is_train:
        expected_columns.append(TARGET_COLUMN)
    missing_cols = set(expected_columns) - set(df.columns)
    if missing_cols:
        report["valid"] = False
        report["warnings"].append(f"Missing expected columns: {missing_cols}")
    return report


def create_derived_features(df):
    df = df.copy()
    if "ApplicantIncome" in df.columns and "CoapplicantIncome" in df.columns:
        df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
        df["TotalIncome"] = df["TotalIncome"].replace(0, np.nan)
        df["TotalIncome_log"] = np.log1p(df["TotalIncome"].fillna(1))
    if "LoanAmount" in df.columns and "Loan_Amount_Term" in df.columns:
        df["EMI_Ratio"] = df["LoanAmount"] / (df["Loan_Amount_Term"].replace(0, np.nan))
        df["EMI_Ratio"] = df["EMI_Ratio"].fillna(0)
    if "TotalIncome" in df.columns and "LoanAmount" in df.columns:
        df["IncomeToLoan"] = df["TotalIncome"] / (df["LoanAmount"].replace(0, np.nan))
        df["IncomeToLoan"] = df["IncomeToLoan"].fillna(0)
    return df


def clean_data(df, is_train=True):
    df = df.copy()
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()
            df[col] = df[col].fillna(mode_val[0] if len(mode_val) > 0 else "Unknown")
    for col in NUMERICAL_COLUMNS:
        if col in df.columns and df[col].isnull().any():
            if col == "Credit_History":
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())
    if "Dependents" in df.columns:
        df["Dependents"] = df["Dependents"].replace("3+", "3").astype(float).fillna(0).astype(int).astype(str)
    return df


def handle_outliers(df, columns=None):
    df = df.copy()
    columns = columns or ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
    for col in columns:
        if col not in df.columns:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def encode_categorical(df, label_encoders=None, fit=True):
    df = df.copy()
    encoders = label_encoders or {}
    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        if fit and col not in encoders:
            encoders[col] = LabelEncoder()
            df[col] = encoders[col].fit_transform(df[col].astype(str))
        elif col in encoders:
            df[col] = df[col].astype(str).apply(
                lambda x: encoders[col].transform([x])[0] if x in encoders[col].classes_ else -1
            )
    return df, encoders


def preprocess_pipeline(train_df, test_df=None, handle_outliers_flag=True, scale=True):
    train_clean = clean_data(train_df, is_train=True)
    test_clean = clean_data(test_df, is_train=False) if test_df is not None else None
    if handle_outliers_flag:
        train_clean = handle_outliers(train_clean)
        if test_clean is not None:
            test_clean = handle_outliers(test_clean)
    X_train = train_clean.drop(columns=[TARGET_COLUMN], errors="ignore")
    y_train = train_clean[TARGET_COLUMN].map({"Y": 1, "N": 0}) if TARGET_COLUMN in train_clean.columns else None
    X_train, encoders = encode_categorical(X_train, fit=True)
    if test_clean is not None:
        X_test = test_clean.drop(columns=[TARGET_COLUMN], errors="ignore")
        X_test, _ = encode_categorical(X_test, label_encoders=encoders, fit=False)
    else:
        X_test = None
    X_train = create_derived_features(X_train)
    X_train = X_train.fillna(0)
    if X_test is not None:
        X_test = create_derived_features(X_test)
        X_test = X_test.fillna(0)
    preprocessor = {"encoders": encoders, "scaler": None}
    if scale:
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
        preprocessor["scaler"] = scaler
        if X_test is not None:
            X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    return X_train, y_train, X_test, preprocessor


def select_features_anova(X, y, k=10):
    selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    scores = pd.Series(selector.scores_, index=X.columns)
    selected_cols = X.columns[selector.get_support()].tolist()
    return pd.DataFrame(X_selected, columns=selected_cols, index=X.index), scores, selected_cols


def get_feature_importance_rf(X, y):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    return pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)


def get_models():
    return {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "SVM": SVC(random_state=RANDOM_STATE, probability=True),
    }


def get_param_grids():
    return {
        "Logistic Regression": {"C": [0.1, 1, 10], "solver": ["lbfgs"]},
        "Decision Tree": {"max_depth": [5, 10, None], "min_samples_split": [2, 5]},
        "Random Forest": {"n_estimators": [100, 150], "max_depth": [5, 10], "min_samples_split": [2, 5]},
        "Gradient Boosting": {"n_estimators": [100], "max_depth": [3, 5], "learning_rate": [0.1, 0.2]},
        "K-Nearest Neighbors": {"n_neighbors": [5, 11, 21], "weights": ["uniform", "distance"]},
        "SVM": {"C": [0.1, 1], "kernel": ["rbf"]},
    }


def train_baseline_models(X_train, y_train):
    models = get_models()
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring="accuracy")
        model.fit(X_train, y_train)
        results[name] = (model, scores.mean(), scores.std())
    return results


def optimize_model(model_name, X_train, y_train):
    models = get_models()
    param_grids = get_param_grids()
    if model_name not in models or model_name not in param_grids:
        raise ValueError(f"Unknown model: {model_name}")
    grid_search = GridSearchCV(
        models[model_name],
        param_grids[model_name],
        cv=GRID_SEARCH_CV,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_score_, grid_search.cv_results_


def optimize_all_models(X_train, y_train):
    models = get_models()
    try:
        model_names = OPTIMIZE_MODELS if OPTIMIZE_MODELS else list(models.keys())
    except (ImportError, AttributeError):
        model_names = list(models.keys())
    results = {}
    for name in model_names:
        if name not in models:
            continue
        print(f"  Optimizing {name}...")
        best_model, best_score, _ = optimize_model(name, X_train, y_train)
        results[name] = {"model": best_model, "score": best_score}
    best_name = max(results, key=lambda k: results[k]["score"])
    return {
        "best_model_name": best_name,
        "best_model": results[best_name]["model"],
        "best_score": results[best_name]["score"],
        "all_results": results,
    }


def save_model(model, name):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name.replace(' ', '_').lower()}.joblib"
    joblib.dump(model, path)
    return path


def evaluate_model(model, X_train, y_train, X_test=None, y_test=None):
    y_pred_train = model.predict(X_train)
    metrics = {
        "train_accuracy": accuracy_score(y_train, y_pred_train),
        "train_precision": precision_score(y_train, y_pred_train, zero_division=0),
        "train_recall": recall_score(y_train, y_pred_train, zero_division=0),
        "train_f1": f1_score(y_train, y_pred_train, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        metrics["train_roc_auc"] = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    if X_test is not None and y_test is not None:
        y_pred_test = model.predict(X_test)
        metrics["test_accuracy"] = accuracy_score(y_test, y_pred_test)
        metrics["test_precision"] = precision_score(y_test, y_pred_test, zero_division=0)
        metrics["test_recall"] = recall_score(y_test, y_pred_test, zero_division=0)
        metrics["test_f1"] = f1_score(y_test, y_pred_test, zero_division=0)
        if hasattr(model, "predict_proba"):
            metrics["test_roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred_test)
        metrics["classification_report"] = classification_report(y_test, y_pred_test)
    return metrics


def print_evaluation_report(metrics, model_name="Model"):
    print(f"\n{'='*60}")
    print(f"  {model_name} - Evaluation Report")
    print(f"{'='*60}")
    print(f"\nTraining Metrics:")
    print(f"  Accuracy:  {metrics.get('train_accuracy', 0):.4f}")
    print(f"  Precision: {metrics.get('train_precision', 0):.4f}")
    print(f"  Recall:    {metrics.get('train_recall', 0):.4f}")
    print(f"  F1-Score:  {metrics.get('train_f1', 0):.4f}")
    if "train_roc_auc" in metrics:
        print(f"  ROC-AUC:   {metrics['train_roc_auc']:.4f}")
    if "test_accuracy" in metrics:
        print(f"\nTest Metrics:")
        print(f"  Accuracy:  {metrics['test_accuracy']:.4f}")
        print(f"  Precision: {metrics['test_precision']:.4f}")
        print(f"  Recall:    {metrics['test_recall']:.4f}")
        print(f"  F1-Score:  {metrics['test_f1']:.4f}")
        if "test_roc_auc" in metrics:
            print(f"  ROC-AUC:   {metrics['test_roc_auc']:.4f}")
        if "confusion_matrix" in metrics:
            print(f"\nConfusion Matrix:")
            print(metrics["confusion_matrix"])
        if "classification_report" in metrics:
            print(f"\nClassification Report:")
            print(metrics["classification_report"])
    print(f"{'='*60}\n")


def analyze_approval_by_feature(df, feature, target=TARGET_COLUMN):
    if target not in df.columns or feature not in df.columns:
        return pd.DataFrame()
    df_temp = df.copy()
    target_vals = df[target]
    if target_vals.dtype == object or target_vals.dtype.name == "string":
        df_temp["_target_bin"] = (target_vals == "Y").astype(int)
    else:
        df_temp["_target_bin"] = pd.to_numeric(target_vals, errors="coerce").fillna(0).astype(int)
    analysis = df_temp.groupby(feature).agg(
        total=("_target_bin", "count"),
        approved=("_target_bin", "sum"),
        approval_rate=("_target_bin", "mean"),
    ).reset_index()
    analysis.columns = [feature, "count", "approved", "approval_rate"]
    return analysis


def generate_decision_rules_insights(feature_importances, approval_analysis):
    insights = []
    top_3 = feature_importances.head(3)
    insights.append("TOP FACTORS INFLUENCING LOAN APPROVAL:")
    for i, (feat, imp) in enumerate(top_3.items(), 1):
        insights.append(f"  {i}. {feat} (importance: {imp:.3f})")
    if "Credit_History" in approval_analysis:
        ch = approval_analysis["Credit_History"]
        if not ch.empty and "approval_rate" in ch.columns:
            feat_col = ch.columns[0]
            for _, row in ch.iterrows():
                if row.get("approval_rate", 0) > 0.8:
                    insights.append(f"\nApplicants with Credit_History={row.get(feat_col, '?')} have {row['approval_rate']*100:.1f}% approval rate.")
    if "TotalIncome_log" in feature_importances.index or "ApplicantIncome" in feature_importances.index:
        insights.append("\nIncome level significantly impacts approval likelihood.")
    return insights


def save_analysis_report(feature_importances, approval_analyses, insights, output_path=None):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = output_path or REPORTS_DIR / "factor_analysis_report.txt"
    with open(output_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("LOAN APPROVAL - FACTOR ANALYSIS REPORT\n")
        f.write("Skillario AI-Based Decision Support System\n")
        f.write("=" * 60 + "\n\n")
        f.write("FEATURE IMPORTANCE RANKING:\n")
        f.write("-" * 40 + "\n")
        for i, (feat, imp) in enumerate(feature_importances.items(), 1):
            f.write(f"  {i:2d}. {feat}: {imp:.4f}\n")
        f.write("\n\nDECISION SUPPORT INSIGHTS:\n")
        f.write("-" * 40 + "\n")
        for insight in insights:
            f.write(insight + "\n")
        f.write("\n" + "=" * 60 + "\n")
    return output_path


def run_full_pipeline():
    print("\n" + "=" * 60)
    print("  AI-BASED LOAN APPROVAL SYSTEM")
    print("  Skillario - Decision Support for Financial Applications")
    print("=" * 60)
    for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print("\n[1/6] Loading data...")
    if not (RAW_DATA_DIR / TRAIN_FILE).exists():
        print("  Creating sample data...")
        create_sample_dataset()
    try:
        train_df, test_df = load_loan_data()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nTo get the dataset: Run 'python create_sample_data.py' or download from Kaggle")
        return
    validation = validate_data(train_df, is_train=True)
    print(f"  Loaded {validation['rows']} training samples, {len(validation['columns'])} columns")
    print("\n[2/6] Preprocessing data...")
    X_train, y_train, X_test, preprocessor = preprocess_pipeline(train_df, test_df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train, y_train, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_train
    )
    print(f"  Training set: {len(X_tr)} samples | Test set: {len(X_te)} samples")
    print("\n[3/6] Feature selection...")
    X_tr_selected, anova_scores, selected_cols = select_features_anova(X_tr, y_tr, k=min(12, X_tr.shape[1]))
    X_te_selected = X_te[selected_cols] if set(selected_cols).issubset(X_te.columns) else X_te
    print(f"  Selected {len(selected_cols)} features: {selected_cols}")
    print("\n[4/6] Training and optimizing models...")
    baseline_results = train_baseline_models(X_tr_selected, y_tr)
    print("\n  Baseline model comparison:")
    for name, (model, mean_score, std_score) in baseline_results.items():
        print(f"    {name}: {mean_score:.4f} (+/- {std_score:.4f})")
    best_baseline = max(baseline_results, key=lambda k: baseline_results[k][1])
    print(f"\n  Best baseline: {best_baseline}")
    print("\n  Running hyperparameter optimization...")
    opt_results = optimize_all_models(X_tr_selected, y_tr)
    best_model = opt_results["best_model"]
    best_name = opt_results["best_model_name"]
    print(f"  Best optimized model: {best_name} (CV accuracy: {opt_results['best_score']:.4f})")
    save_model(best_model, best_name)
    pipeline_artifact = {
        "model": best_model,
        "preprocessor": preprocessor,
        "selected_columns": selected_cols,
    }
    joblib.dump(pipeline_artifact, MODELS_DIR / "pipeline.joblib")
    print(f"  Model saved to {MODELS_DIR}")
    print("\n[5/6] Model evaluation...")
    metrics = evaluate_model(best_model, X_tr_selected, y_tr, X_te_selected, y_te)
    print_evaluation_report(metrics, best_name)
    print("\n[6/6] Factor analysis - Decision support insights...")
    feature_importance = get_feature_importance_rf(X_tr_selected, y_tr)
    approval_analyses = {}
    for feat in ["Credit_History", "Education", "Property_Area", "Married"]:
        if feat in train_df.columns:
            approval_analyses[feat] = analyze_approval_by_feature(train_df, feat)
    insights = generate_decision_rules_insights(feature_importance, approval_analyses)
    for insight in insights:
        print(insight)
    report_path = save_analysis_report(feature_importance, approval_analyses, insights)
    print(f"\n  Full report saved to: {report_path}")
    print("\n" + "=" * 60)
    print("  Pipeline complete. System ready for decision support.")
    print("=" * 60 + "\n")


def load_pipeline():
    pipeline_path = MODELS_DIR / "pipeline.joblib"
    if not pipeline_path.exists():
        raise FileNotFoundError(f"No pipeline found in {MODELS_DIR}. Run pipeline first.")
    return joblib.load(pipeline_path)


def prepare_features(df, preprocessor=None):
    df = clean_data(df, is_train=False)
    df = df.drop(columns=["Loan_ID"], errors="ignore")
    encoders = preprocessor.get("encoders", {}) if preprocessor else {}
    df, _ = encode_categorical(df, label_encoders=encoders, fit=False)
    df = create_derived_features(df)
    df = df.fillna(0)
    if preprocessor and preprocessor.get("scaler"):
        scaler = preprocessor["scaler"]
        if hasattr(scaler, "feature_names_in_"):
            req_cols = list(scaler.feature_names_in_)
            for c in req_cols:
                if c not in df.columns:
                    df[c] = 0
            df = df[req_cols]
        df = pd.DataFrame(scaler.transform(df), columns=df.columns, index=df.index)
    return df


def predict_single(applicant, pipeline=None):
    if pipeline is None:
        pipeline = load_pipeline()
    df = pd.DataFrame([applicant])
    df = prepare_features(df, pipeline.get("preprocessor"))
    df = df[pipeline["selected_columns"]]
    model = pipeline["model"]
    proba = model.predict_proba(df)[0, 1] if hasattr(model, "predict_proba") else float(model.predict(df)[0])
    pred = 1 if proba >= 0.5 else 0
    return {"prediction": "Approved" if pred == 1 else "Rejected", "probability": float(proba)}


def download_dataset():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "kaggle", "datasets", "download",
                "-d", KAGGLE_DATASET,
                "-p", str(RAW_DATA_DIR),
                "--unzip",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print(f"Dataset downloaded successfully to {RAW_DATA_DIR}")
            print("Files:", list(RAW_DATA_DIR.glob("*")))
        else:
            print("Kaggle API error:", result.stderr)
    except FileNotFoundError:
        print("Kaggle CLI not found. Install with: pip install kaggle")


def create_sample_dataset(n_train=500, n_test=150):
    np.random.seed(RANDOM_STATE)
    def make_df(n):
        df = pd.DataFrame({
            "Loan_ID": [f"LP{i:05d}" for i in range(n)],
            "Gender": np.random.choice(["Male", "Female"], n, p=[0.8, 0.2]),
            "Married": np.random.choice(["Yes", "No"], n, p=[0.65, 0.35]),
            "Dependents": np.random.choice(["0", "1", "2", "3+"], n, p=[0.45, 0.25, 0.2, 0.1]),
            "Education": np.random.choice(["Graduate", "Not Graduate"], n, p=[0.78, 0.22]),
            "Self_Employed": np.random.choice(["Yes", "No"], n, p=[0.15, 0.85]),
            "ApplicantIncome": np.random.lognormal(9, 0.6, n).astype(int),
            "CoapplicantIncome": np.random.exponential(2000, n).astype(int),
            "LoanAmount": (np.random.lognormal(5.2, 0.5, n) * 50).astype(int),
            "Loan_Amount_Term": np.random.choice([12, 36, 60, 84, 120, 180, 240, 300, 360], n),
            "Credit_History": np.random.choice([0, 1, np.nan], n, p=[0.15, 0.75, 0.1]),
            "Property_Area": np.random.choice(["Urban", "Semiurban", "Rural"], n, p=[0.35, 0.35, 0.3]),
        })
        return df
    train = make_df(n_train)
    credit_ok = train["Credit_History"].fillna(0)
    income_high = train["ApplicantIncome"] > train["ApplicantIncome"].median()
    loan_reasonable = train["LoanAmount"] < train["ApplicantIncome"] * 5
    prob_approve = 0.3 + 0.4 * credit_ok + 0.15 * income_high.astype(int) + 0.15 * loan_reasonable.astype(int)
    prob_approve = np.clip(prob_approve + np.random.normal(0, 0.1, n_train), 0, 1)
    train[TARGET_COLUMN] = np.where(prob_approve > 0.5, "Y", "N")
    test = make_df(n_test)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(RAW_DATA_DIR / "train.csv", index=False)
    test.to_csv(RAW_DATA_DIR / "test.csv", index=False)
    print(f"Sample data created: {n_train} train, {n_test} test -> {RAW_DATA_DIR}")


if __name__ == "__main__":
    run_full_pipeline()
