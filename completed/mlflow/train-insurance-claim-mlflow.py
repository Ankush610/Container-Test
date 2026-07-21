"""
Insurance Claim Prediction - Logistic Regression with MLflow Tracking
Converted from 2_2_Logistic_Regression.ipynb

Usage:
    python train_insurance_claim_mlflow.py --data-path Insurance_Claim.csv \
        --tracking-uri http://localhost:5000 --experiment-name insurance-claim
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless, safe for container / non-GUI runs
import matplotlib.pyplot as plt
import seaborn as sns

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", type=str, default="Insurance_Claim.csv")
    p.add_argument("--tracking-uri", type=str, default="http://localhost:5000")
    p.add_argument("--experiment-name", type=str, default="insurance-claim-logreg")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--run-name", type=str, default=None)
    return p.parse_args()


def load_and_clean(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)

    # Missing value handling (same strategy as notebook)
    df["age"] = df["age"].ffill()
    df["bmi"] = df["bmi"].fillna(df["bmi"].mean())
    df["region"] = df["region"].fillna(df["region"].mode()[0])
    df["charges"] = df["charges"].fillna(df["charges"].mean())

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gender"] = df["gender"].astype("category").cat.codes
    df["smoker"] = df["smoker"].astype("category").cat.codes
    df = pd.get_dummies(df, columns=["region"], drop_first=True, dtype=np.int16)
    df["insuranceclaim"] = df["insuranceclaim"].astype("category").cat.codes
    return df


def remove_outliers_iqr(df: pd.DataFrame, cols) -> pd.DataFrame:
    for col in cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[df[col] <= (Q3 + 1.5 * IQR)]
        df = df[df[col] >= (Q1 - 1.5 * IQR)]
    return df.reset_index(drop=True)


def log_confusion_matrix_artifact(cm, labels=("No Claim", "Claim")):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    mlflow.log_artifact("confusion_matrix.png")
    plt.close(fig)


def log_feature_importance_artifact(model, feature_names):
    coefs = pd.Series(model.coef_[0], index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    coefs.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Logistic Regression Coefficients")
    ax.set_xlabel("Coefficient value")
    plt.tight_layout()
    fig.savefig("feature_importance.png", dpi=150)
    mlflow.log_artifact("feature_importance.png")
    plt.close(fig)


def main():
    args = parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name=args.run_name):

        # ---- Params ----
        mlflow.log_params({
            "test_size": args.test_size,
            "random_state": args.random_state,
            "max_iter": args.max_iter,
            "model_type": "LogisticRegression",
            "outlier_removal": "IQR (age, bmi, charges)",
        })

        # ---- Data prep ----
        df = load_and_clean(args.data_path)
        mlflow.log_metric("rows_after_clean", df.shape[0])

        df = encode_features(df)
        df = remove_outliers_iqr(df, ["age", "bmi", "charges"])
        mlflow.log_metric("rows_after_outlier_removal", df.shape[0])

        # drop weak/redundant columns as in notebook
        training_data = df.drop(["gender", "region_southwest"], axis=1)

        x = training_data.drop("insuranceclaim", axis=1)
        y = training_data["insuranceclaim"]

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=args.test_size,
            random_state=args.random_state, stratify=y
        )

        # ---- Train ----
        logmodel = LogisticRegression(max_iter=args.max_iter)
        logmodel.fit(x_train, y_train)

        # ---- Evaluate ----
        y_pred = logmodel.predict(x_test)
        y_proba = logmodel.predict_proba(x_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc,
        })

        print(classification_report(y_test, y_pred))
        cm = confusion_matrix(y_test, y_pred)
        print(cm)

        # ---- Artifacts ----
        log_confusion_matrix_artifact(cm)
        log_feature_importance_artifact(logmodel, x.columns)

        # classification report as text artifact
        with open("classification_report.txt", "w") as f:
            f.write(classification_report(y_test, y_pred))
        mlflow.log_artifact("classification_report.txt")

        # ---- Model ----
        mlflow.sklearn.log_model(
            logmodel,
            artifact_path="model",
            input_example=x_train.iloc[:5],
        )

        run = mlflow.active_run()
        print(f"\nMLflow run ID: {run.info.run_id}")
        print(f"Tracking URI:  {args.tracking_uri}")
        print(f"Experiment:    {args.experiment_name}")
        print(f"Accuracy={acc:.4f}  F1={f1:.4f}  ROC-AUC={auc:.4f}")


if __name__ == "__main__":
    main()
