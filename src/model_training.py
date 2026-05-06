import xgboost as xgb
import mlflow
import mlflow.xgboost
import datetime

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score


def train_model(df):
    # 1. Prepare Data
    X = df.drop(columns=['diagnosis'], errors='ignore')
    y = df['diagnosis']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 2. Define Model
    model = xgb.XGBClassifier()

    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1]
    }

    with mlflow.start_run(run_name="Training_Phase", nested=True):

        # 3. Cross Validation
        print("🔁 Running Cross Validation...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()

        mlflow.log_metric("cv_accuracy_mean", cv_mean)
        print(f"CV Accuracy: {cv_mean:.4f}")

        # 4. Hyperparameter Tuning
        print("🔍 GridSearch...")
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=3,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_

        mlflow.log_params(grid_search.best_params_)

        # 5. Train final model
        best_model.fit(X_train, y_train)

        # 6. Test model (quick validation)
        y_pred = best_model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)

        mlflow.log_metric("test_accuracy", test_acc)

        # 7. End date
        end_date = datetime.datetime.now()
        mlflow.log_param("end_date", end_date.strftime("%Y-%m-%d %H:%M:%S"))

        # 8. Save model
        mlflow.xgboost.log_model(best_model, "model")

    return best_model, X_test, y_test