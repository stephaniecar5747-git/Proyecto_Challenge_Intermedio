import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    # Descriptive Statistics
    print("--- Data Info ---")
    print(df.info())

    print("\n--- Data Describe ---")
    print(df.describe())

    print("\n--- Value Counts (Diagnosis) ---")
    print(df['diagnosis'].value_counts())

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # Convert Target to Binary - M (Malignant) becomes 1, B (Benign) becomes 0
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

    # Check for non-numeric characters (excluding diagnosis which is mapped)
    print("\n--- Non-numeric check ---")
    print(df.apply(lambda x: pd.to_numeric(x, errors='coerce').isna().sum()))

    # Data Normalization
    # We normalize the features but keep the diagnosis column separate
    features = df.drop(columns=['diagnosis'])
    scaler = StandardScaler()
    normalized_features = scaler.fit_transform(features)
    
    # Recombine into a DataFrame
    df_normalized = pd.DataFrame(normalized_features, columns=features.columns)
    df_normalized['diagnosis'] = df['diagnosis'].values

    return df_normalized

# Load the previously cleaned data
df = pd.read_csv('data/clean_dataset.csv')

# Run preprocessing
df_processed = preprocess_data(df)