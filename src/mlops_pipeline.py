import pandas as pd
import mlflow
from preprocessing import preprocess_data
from model_training import train_model
from evaluation import evaluate_model

def run_pipeline():
    # Set Tracking URL (localhost)
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Diagnosis_Prediction_Pipeline")

    with mlflow.start_run(run_name="Full_MLOps_Execution"):
        # Stage 1: Preprocessing
        df_raw = pd.read_csv('data/clean_dataset.csv')
        df_processed = preprocess_data(df_raw)
        
        # Stage 2: Training (GridSearch)
        model, X_train, X_test, y_train, y_test = train_model(df_processed)
        
        # Stage 3: Evaluation (Metrics & Artifacts)
        evaluate_model(model, X_train, X_test, y_train, y_test)
        
        print("MLOps Pipeline execution finished.")

if __name__ == "__main__":
    run_pipeline()