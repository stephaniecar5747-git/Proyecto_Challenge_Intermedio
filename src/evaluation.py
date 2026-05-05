import mlflow
import matplotlib.pyplot as plt
import datetime
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

def evaluate_model(model, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name="Model_Evaluation", nested=True):
        # 1. Cross Validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        cv_mean = cv_scores.mean()
        mlflow.log_metric("cv_accuracy_mean", cv_mean)
        print(f"Cross-Validation Accuracy: {cv_mean:.4f}")

        # 2. Test Model & Accuracy
        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("test_accuracy", test_acc)
        print(f"Test Accuracy: {test_acc:.4f}")

        # 3. End Date and Time
        end_date = datetime.datetime.now()
        mlflow.log_param("end_date", end_date.strftime("%Y-%m-%d %H:%M:%S"))
        print(f"Model Run Completed at: {end_date}")

        # 4. Save and Log Plot Artifact
        fig, ax = plt.subplots()
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax)
        plt.title("Confusion Matrix")
        
        plot_path = "evaluation_plot.png"
        plt.savefig(plot_path)
        mlflow.log_artifact(plot_path)
        
        return test_acc