import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import datetime

# Import the preprocessing function from preprocessing.py
from preprocessing import preprocess_data

# 1. Run the imported preprocessing function with raw data
#df_raw = pd.read_csv('data/clean_dataset.csv')
#df_processed = preprocess_data(df_raw) 

# 2. Define X and y
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

# 3. Split into Train and Test Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Training Model (Construction)
model_xgb = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5)
model_xgb.fit(X_train, y_train)

# 5. Cross Validation
cv_scores = cross_val_score(model_xgb, X_train, y_train, cv=5)
print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f}")

# 6. Test Model & End Date
y_pred = model_xgb.predict(X_test)
end_date = datetime.datetime.now()

print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Model Run Completed at: {end_date}")