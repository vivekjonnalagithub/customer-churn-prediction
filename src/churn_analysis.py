"""
Customer Churn Prediction - end-to-end pipeline
================================================
Read -> Clean -> Explore -> Model -> Evaluate -> Explain

Run from the project root:
    python src/churn_analysis.py

Outputs (charts, metrics, predictions) are written to ./outputs
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Telco-Customer-Churn.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# 1. READ
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    print(f"[read] {df.shape[0]} rows x {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 2. CLEAN
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    report = {}

    # (a) TotalCharges is read as text because some rows contain a blank " "
    blanks = (df["TotalCharges"].str.strip() == "").sum()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    report["TotalCharges_blank_values"] = int(blanks)

    # Those blanks are all brand-new customers (tenure == 0): they have not been
    # billed yet, so the correct value is 0, not the column mean.
    print(f"[clean] blank TotalCharges: {blanks}, tenure of those rows:",
          df.loc[df["TotalCharges"].isna(), "tenure"].unique())
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # (b) customerID is a unique identifier - no predictive value
    df = df.drop(columns=["customerID"])

    # (c) Duplicate rows
    dups = df.duplicated().sum()
    report["duplicate_rows_found"] = int(dups)
    # Duplicates here are different customers with identical attributes,
    # (IDs were unique) so we keep them.

    # (d) Collapse redundant categories: "No internet service" / "No phone service"
    #     already captured by InternetService / PhoneService columns.
    for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies", "MultipleLines"]:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})

    # (e) Target to 0/1, SeniorCitizen to readable category
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # (f) Feature engineering
    df["AvgMonthlySpend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"],
                                     df["MonthlyCharges"])
    services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    df["NumServices"] = (df[services] == "Yes").sum(axis=1) + (df["InternetService"] != "No")
    df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-12m", "13-24m", "25-48m", "49-72m"]).astype(str)

    report["missing_after_cleaning"] = int(df.isna().sum().sum())
    report["churn_rate"] = round(df["Churn"].mean(), 4)
    print(f"[clean] churn rate: {df['Churn'].mean():.1%} (imbalanced classes)")
    with open(OUT / "cleaning_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return df


# ---------------------------------------------------------------------------
# 3. EXPLORE
# ---------------------------------------------------------------------------
def explore(df: pd.DataFrame) -> dict:
    insights = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, col in zip(axes.flat[:3], ["Contract", "InternetService", "PaymentMethod"]):
        rate = df.groupby(col)["Churn"].mean().sort_values(ascending=False)
        insights[col] = {k: round(v, 3) for k, v in rate.items()}
        sns.barplot(x=rate.values * 100, y=rate.index, ax=ax, color="#3b6ea8")
        ax.set_xlabel("Churn rate (%)")
        ax.set_ylabel("")
        ax.set_title(f"Churn rate by {col}")

    sns.histplot(data=df, x="tenure", hue="Churn", bins=36, multiple="stack",
                 ax=axes.flat[3], palette={0: "#9bb7d4", 1: "#c0392b"})
    axes.flat[3].set_title("Tenure distribution (1 = churned)")
    plt.tight_layout()
    plt.savefig(OUT / "eda_churn_drivers.png", dpi=130)
    plt.close()

    tenure_rate = df.groupby("TenureGroup")["Churn"].mean()
    insights["TenureGroup"] = {k: round(v, 3) for k, v in tenure_rate.items()}
    return insights


# ---------------------------------------------------------------------------
# 4. MODEL
# ---------------------------------------------------------------------------
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
    ])


def evaluate(name, model, X_test, y_test, threshold=0.5) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "model": name,
        "threshold": threshold,
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
    }


def train_models(df: pd.DataFrame):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    # stratify keeps the same churn % in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # Majority-class baseline: what accuracy do we get by predicting "no churn" always?
    baseline_acc = 1 - y_test.mean()
    print(f"[model] always-'No' baseline accuracy: {baseline_acc:.1%}  <- why accuracy alone misleads")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Model A: Logistic Regression (interpretable baseline)
    logreg = Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    logreg_search = GridSearchCV(logreg, {"clf__C": [0.01, 0.1, 1, 10]},
                                 scoring="roc_auc", cv=cv, n_jobs=-1)
    logreg_search.fit(X_train, y_train)

    # Model B: Random Forest (non-linear, captures interactions)
    rf = Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_search = GridSearchCV(rf, {
        "clf__n_estimators": [300],
        "clf__max_depth": [6, 10, None],
        "clf__min_samples_leaf": [1, 5, 10],
    }, scoring="roc_auc", cv=cv, n_jobs=-1)
    rf_search.fit(X_train, y_train)

    results = [
        evaluate("Logistic Regression", logreg_search.best_estimator_, X_test, y_test),
        evaluate("Random Forest", rf_search.best_estimator_, X_test, y_test),
    ]
    for r, s in zip(results, [logreg_search, rf_search]):
        r["best_params"] = s.best_params_
        r["cv_roc_auc"] = round(s.best_score_, 3)
    return results, logreg_search.best_estimator_, rf_search.best_estimator_, X_test, y_test, baseline_acc


# ---------------------------------------------------------------------------
# 5. EVALUATE + EXPLAIN
# ---------------------------------------------------------------------------
def plot_evaluation(models: dict, X_test, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for name, m in models.items():
        RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC curve (test set)")
    for ax, (name, m) in zip(axes[1:], models.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_test, m.predict(X_test)),
                               display_labels=["Stay", "Churn"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Confusion matrix - {name}")
        ax.grid(False)
    plt.tight_layout()
    plt.savefig(OUT / "model_evaluation.png", dpi=130)
    plt.close()


def explain_logreg(model) -> pd.DataFrame:
    """Odds ratios: how much each feature multiplies the odds of churning."""
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"feature": names, "coef": coefs, "odds_ratio": np.exp(coefs)})
    df["feature"] = df["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return df.sort_values("coef", key=abs, ascending=False)


def explain_permutation(model, X_test, y_test) -> pd.DataFrame:
    """Model-agnostic: how much ROC-AUC drops when a column is shuffled."""
    r = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                               n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_test.columns, "importance": r.importances_mean,
                        "std": r.importances_std}).sort_values("importance", ascending=False)
    top = imp.head(12).iloc[::-1]
    plt.figure(figsize=(8, 5.5))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#3b6ea8")
    plt.xlabel("Drop in ROC-AUC when shuffled")
    plt.title("What drives churn? (permutation importance, Random Forest)")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=130)
    plt.close()
    return imp


def main():
    df = clean_data(load_data())
    insights = explore(df)
    results, logreg, rf, X_test, y_test, baseline_acc = train_models(df)

    models = {"Logistic Regression": logreg, "Random Forest": rf}
    plot_evaluation(models, X_test, y_test)
    odds = explain_logreg(logreg)
    perm = explain_permutation(rf, X_test, y_test)

    # Pick the better model by ROC-AUC and save test-set risk scores
    best_name = max(results, key=lambda r: r["roc_auc"])["model"]
    best = models[best_name]
    scored = X_test.copy()
    scored["churn_probability"] = best.predict_proba(X_test)[:, 1].round(3)
    scored["actual_churn"] = y_test.values
    scored.sort_values("churn_probability", ascending=False).to_csv(OUT / "test_predictions.csv", index=False)

    summary = {
        "baseline_accuracy_always_no": round(baseline_acc, 3),
        "results": results,
        "best_model": best_name,
        "eda_churn_rates": insights,
        "top_logreg_odds_ratios": odds.head(10).round(3).to_dict(orient="records"),
        "top_permutation_importance": perm.head(10).round(4).to_dict(orient="records"),
    }
    with open(OUT / "results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n=== RESULTS (test set) ===")
    print(pd.DataFrame(results).drop(columns=["best_params"]).to_string(index=False))
    print(f"\nBest model: {best_name}")
    print("\nTop churn drivers (Random Forest, permutation importance):")
    print(perm.head(8).to_string(index=False))
    print("\nTop Logistic Regression odds ratios (>1 raises churn odds, <1 lowers):")
    print(odds.head(8)[["feature", "odds_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()
