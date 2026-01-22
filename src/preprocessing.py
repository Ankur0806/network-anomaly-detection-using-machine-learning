import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    # Drop label if exists
    X = df.drop(columns=['label'], errors='ignore')

    # Convert categorical to numeric
    X = pd.get_dummies(X)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled
