"""
=============================================================
  Machine Learning - Predictive Healthcare Analytics
=============================================================
  Tools  : Python · Pandas · NumPy · Scikit-learn
           Matplotlib · Seaborn · Imbalanced-learn (SMOTE)
  Models : Logistic Regression · Random Forest
  Task   : Binary disease prediction (heart disease dataset)
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

# Optional – comment out if imblearn not installed
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  1. DATA LOADING
# ─────────────────────────────────────────────

def load_data(path: str = None) -> pd.DataFrame:
    """
    Load the heart disease dataset.
    If no path is given, a synthetic dataset is generated for demo.
    Replace `path` with your actual CSV file path.

    UCI Heart Disease columns:
        age, sex, cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal, target
    """
    if path:
        df = pd.read_csv(path)
    else:
        print("[INFO] No path provided – generating synthetic dataset for demo.\n")
        np.random.seed(42)
        n = 2768
        df = pd.DataFrame({
            "age":      np.random.randint(29, 77, n),
            "sex":      np.random.randint(0, 2, n),
            "cp":       np.random.randint(0, 4, n),
            "trestbps": np.random.randint(94, 200, n),
            "chol":     np.random.randint(126, 564, n),
            "fbs":      np.random.randint(0, 2, n),
            "restecg":  np.random.randint(0, 3, n),
            "thalach":  np.random.randint(71, 202, n),
            "exang":    np.random.randint(0, 2, n),
            "oldpeak":  np.round(np.random.uniform(0, 6.2, n), 1),
            "slope":    np.random.randint(0, 3, n),
            "ca":       np.random.randint(0, 4, n),
            "thal":     np.random.randint(0, 3, n),
        })
        # synthetic target correlated with key features
        score = (
            (df["age"] > 55).astype(int)
            + (df["cp"] == 0).astype(int)
            + (df["thalach"] < 140).astype(int)
            + (df["exang"] == 1).astype(int)
            + (df["oldpeak"] > 2).astype(int)
            + (df["ca"] > 1).astype(int)
        )
        df["target"] = (score >= 3).astype(int)
    return df


# ─────────────────────────────────────────────
#  2. DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, duplicates, and type corrections."""
    print("── Data Cleaning ─────────────────────────────────")
    print(f"Original shape : {df.shape}")

    # Drop duplicates
    df = df.drop_duplicates()
    print(f"After dedup    : {df.shape}")

    # Report missing values
    missing = df.isnull().sum()
    if missing.any():
        print(f"\nMissing values detected:\n{missing[missing > 0]}")
        # Fill numeric columns with median
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        # Fill categorical columns with mode
        cat_cols = df.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
    else:
        print("No missing values found. ✓")

    print(f"Final shape    : {df.shape}\n")
    return df


def encode_categoricals(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """Label-encode categorical string columns."""
    le = LabelEncoder()
    for col in cat_cols:
        if df[col].dtype == object:
            df[col] = le.fit_transform(df[col].astype(str))
    return df


# ─────────────────────────────────────────────
#  3. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new predictive features from existing ones."""
    print("── Feature Engineering ───────────────────────────")

    # Age group bins
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 39, 49, 59, 69, 120],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)

    # Blood pressure severity
    df["bp_severity"] = pd.cut(
        df["trestbps"], bins=[0, 120, 130, 140, 200],
        labels=[0, 1, 2, 3]
    ).astype(int)

    # Interaction: age × cholesterol
    df["age_chol_interaction"] = df["age"] * df["chol"] / 1000

    # Max heart rate relative to age-predicted max (220 − age)
    df["hr_reserve"] = (220 - df["age"] - df["thalach"]).clip(lower=0)

    # Cholesterol risk ratio
    df["chol_risk"] = (df["chol"] / 200).round(3)

    print(f"Features added : age_group, bp_severity, age_chol_interaction,")
    print(f"                 hr_reserve, chol_risk")
    print(f"Total features : {df.shape[1] - 1}\n")
    return df


# ─────────────────────────────────────────────
#  4. MODEL TRAINING
# ─────────────────────────────────────────────

def prepare_data(df: pd.DataFrame, target_col: str = "target"):
    """Split, scale, and optionally oversample the data."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    if SMOTE_AVAILABLE:
        sm = SMOTE(random_state=42)
        X_train_sc, y_train = sm.fit_resample(X_train_sc, y_train)
        print("[INFO] SMOTE oversampling applied.\n")

    return X_train_sc, X_test_sc, y_train, y_test, X.columns.tolist(), scaler


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(max_iter=1000, random_state=42, C=0.5)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────
#  5. EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str):
    """Print full evaluation report for a trained model."""
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba") else None
    )

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\n{'═'*50}")
    print(f"  {model_name}")
    print(f"{'═'*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")

    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        print(f"  AUC-ROC   : {roc_auc:.4f}")
    else:
        fpr, tpr, roc_auc = None, None, None

    print(f"\n{classification_report(y_test, y_pred, target_names=['No Disease','Disease'])}")
    return {"name": model_name, "acc": acc, "prec": prec, "rec": rec,
            "f1": f1, "auc": roc_auc, "fpr": fpr, "tpr": tpr,
            "y_pred": y_pred, "y_prob": y_prob, "model": model}


def cross_validate_model(model, X_train, y_train, model_name: str, cv: int = 5):
    """Run stratified k-fold cross-validation."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1")
    print(f"\n[CV] {model_name} – {cv}-fold F1: "
          f"{scores.mean():.4f} ± {scores.std():.4f}")


# ─────────────────────────────────────────────
#  6. VISUALIZATIONS
# ─────────────────────────────────────────────

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
COLORS = {"pos": "#1D9E75", "neg": "#378ADD", "rf": "#1D9E75", "lr": "#378ADD"}


def plot_class_distribution(y: pd.Series):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = y.value_counts()
    ax.bar(["No Disease", "Disease"], counts.values,
           color=[COLORS["neg"], COLORS["pos"]], edgecolor="white", width=0.5)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 10, str(v), ha="center", fontsize=11)
    ax.set_title("Class Distribution", fontweight="bold")
    ax.set_ylabel("Patient Count")
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150)
    plt.show()
    print("[Saved] class_distribution.png")


def plot_confusion_matrices(results: list, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, res in zip(axes, results):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                    xticklabels=["No Disease", "Disease"],
                    yticklabels=["No Disease", "Disease"])
        ax.set_title(f"Confusion Matrix\n{res['name']}", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150)
    plt.show()
    print("[Saved] confusion_matrices.png")


def plot_roc_curves(results: list, y_test):
    fig, ax = plt.subplots(figsize=(6, 5))
    styles = ["-", "--"]
    colors = [COLORS["rf"], COLORS["lr"]]
    for res, ls, col in zip(results, styles, colors):
        if res["fpr"] is not None:
            ax.plot(res["fpr"], res["tpr"], ls, color=col, lw=2,
                    label=f"{res['name']} (AUC = {res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=150)
    plt.show()
    print("[Saved] roc_curves.png")


def plot_feature_importance(rf_model, feature_names: list, top_n: int = 10):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in reversed(indices)],
        [importances[i] for i in reversed(indices)],
        color=COLORS["rf"]
    )
    ax.set_title("Feature Importance (Random Forest)", fontweight="bold")
    ax.set_xlabel("Mean Decrease in Impurity")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()
    print("[Saved] feature_importance.png")


def plot_metrics_comparison(results: list):
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [COLORS["rf"], COLORS["lr"]]
    for i, res in enumerate(results):
        vals = [res["acc"], res["prec"], res["rec"], res["f1"]]
        ax.bar(x + i * width - width / 2, vals, width, label=res["name"],
               color=colors[i], alpha=0.85)
    ax.set_ylim(0.7, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("metrics_comparison.png", dpi=150)
    plt.show()
    print("[Saved] metrics_comparison.png")


def plot_age_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, color, name in [(1, COLORS["pos"], "Disease"), (0, COLORS["neg"], "No Disease")]:
        ax.hist(df[df["target"] == label]["age"], bins=20, alpha=0.6,
                color=color, label=name, edgecolor="white")
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    ax.set_title("Age Distribution by Disease Outcome", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("age_distribution.png", dpi=150)
    plt.show()
    print("[Saved] age_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap="coolwarm",
                center=0, linewidths=0.4, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=150)
    plt.show()
    print("[Saved] correlation_heatmap.png")


# ─────────────────────────────────────────────
#  7. MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    print("\n" + "═" * 60)
    print("   ML PREDICTIVE HEALTHCARE ANALYTICS PIPELINE")
    print("═" * 60 + "\n")

    # ── Load ──────────────────────────────────────────────
    df = load_data(path=None)          # ← replace with your CSV path

    # ── Clean ─────────────────────────────────────────────
    df = clean_data(df)

    # ── Encode categoricals ───────────────────────────────
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    df = encode_categoricals(df, cat_cols)

    # ── Feature engineering ───────────────────────────────
    df = engineer_features(df)

    # ── EDA visualizations ────────────────────────────────
    print("── Exploratory Data Analysis ─────────────────────")
    plot_class_distribution(df["target"])
    plot_age_distribution(df)
    plot_correlation_heatmap(df)

    # ── Prepare train/test ────────────────────────────────
    X_train, X_test, y_train, y_test, feat_names, scaler = prepare_data(df)

    # ── Train models ──────────────────────────────────────
    print("\n── Training Models ───────────────────────────────")
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    print("Models trained. ✓")

    # ── Cross-validation ──────────────────────────────────
    print("\n── Cross-Validation ──────────────────────────────")
    cross_validate_model(lr_model, X_train, y_train, "Logistic Regression")
    cross_validate_model(rf_model, X_train, y_train, "Random Forest")

    # ── Evaluate ──────────────────────────────────────────
    print("\n── Evaluation Results ────────────────────────────")
    lr_res = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    rf_res = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    results = [rf_res, lr_res]

    # ── Result visualizations ─────────────────────────────
    print("\n── Generating Visualizations ─────────────────────")
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_feature_importance(rf_model, feat_names)
    plot_metrics_comparison(results)

    # ── Final summary ─────────────────────────────────────
    best = max(results, key=lambda r: r["f1"])
    print("\n" + "═" * 60)
    print(f"  Best Model  : {best['name']}")
    print(f"  Accuracy    : {best['acc']:.4f}")
    print(f"  Precision   : {best['prec']:.4f}")
    print(f"  Recall      : {best['rec']:.4f}")
    print(f"  F1 Score    : {best['f1']:.4f}")
    if best["auc"]:
        print(f"  AUC-ROC     : {best['auc']:.4f}")
    print("═" * 60 + "\n")
    print("All charts saved as PNG files in the working directory.")


if __name__ == "__main__":
    main()
