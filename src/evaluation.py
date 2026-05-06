import mlflow
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)


def evaluate_model(model, X_test, y_test):

    with mlflow.start_run(run_name="Evaluation_Phase", nested=True):

        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # 1. Precision
        precision = precision_score(y_test, y_pred)
        mlflow.log_metric("precision", precision)

        # 2. Recall
        recall = recall_score(y_test, y_pred)
        mlflow.log_metric("recall", recall)

        # 3. F1 Score
        f1 = f1_score(y_test, y_pred)
        mlflow.log_metric("f1_score", f1)

        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")

        # 4. Confusion Matrix
        fig_cm, ax = plt.subplots()
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm).plot(ax=ax)
        plt.title("Confusion Matrix")

        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        mlflow.log_artifact(cm_path)

        # 5. ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        mlflow.log_metric("roc_auc", roc_auc)

        fig_roc, ax = plt.subplots()
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        ax.plot([0, 1], [0, 1], linestyle='--')
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()

        roc_path = "roc_curve.png"
        plt.savefig(roc_path)
        mlflow.log_artifact(roc_path)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc
        }