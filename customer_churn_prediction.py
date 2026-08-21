from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}\nPlace your CSV at data/customer_churn.csv")
    return pd.read_csv(path)

def clean_data(df):
    df = df.copy()
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed:")], errors="ignore")
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if "Churn" not in df.columns:
        raise ValueError("Target column 'Churn' was not found.")
    mapping = {"yes":1,"y":1,"1":1,"true":1,"no":0,"n":0,"0":0,"false":0}
    df["Churn"] = df["Churn"].astype(str).str.lower().map(mapping)
    if df["Churn"].isna().any():
        raise ValueError("Churn must contain Yes/No or 1/0 values.")
    return df

def create_eda(df):
    df["Churn"].value_counts().sort_index().plot(kind="bar")
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.ylabel("Customers")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"churn_distribution.png", dpi=150)
    plt.close()
    df.describe(include="all").transpose().to_csv(OUTPUT_DIR/"data_summary.csv")

def build_pipeline(X):
    num = X.select_dtypes(include=["int64","float64"]).columns.tolist()
    cat = X.select_dtypes(include=["object","category","bool"]).columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", LogisticRegression(max_iter=1000))])

def train_and_evaluate(df):
    X, y = df.drop(columns="Churn"), df["Churn"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    prob = pipeline.predict_proba(X_test)[:,1]
    accuracy = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, pred))
    ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, pred)).plot()
    plt.title("Customer Churn - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"confusion_matrix.png", dpi=150)
    plt.close()
    pd.DataFrame({"metric":["accuracy","roc_auc"],"value":[accuracy,auc]}).to_csv(OUTPUT_DIR/"model_metrics.csv", index=False)

def main():
    df = clean_data(load_data(DATA_PATH))
    print("Dataset shape:", df.shape)
    create_eda(df)
    train_and_evaluate(df)
    print("Outputs saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
