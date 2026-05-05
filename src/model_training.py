import xgboost as xgb
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split, GridSearchCV

def train_model(df):
    # 1. Prepare Data
    X = df.drop(columns=['diagnosis', 'id'])
    y = df['diagnosis']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Define Parameter Grid for Optimization
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1]
    }

    with mlflow.start_run(run_name="XGBoost_GridSearch", nested=True):
        print("🔍 Searching for best parameters...")
        grid_search = GridSearchCV(
            xgb.XGBClassifier(),
            param_grid,
            cv=3,
            n_jobs=-1,
            verbose=1
        )
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Log Best Parameters to MLflow
        mlflow.log_params(grid_search.best_params_)
        
        # Log the model artifact
        mlflow.xgboost.log_model(best_model, "model")
        print(f"Best parameters: {grid_search.best_params_}")

    # Return the model and data for the evaluation stage
    return best_model, X_train, X_test, y_train, y_test