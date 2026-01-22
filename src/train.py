import joblib
from src.model import get_model

def train_model(X):
    model = get_model()
    model.fit(X)

    joblib.dump(model, "models/anomaly_model.pkl")
    print("✅ Model trained and saved successfully!")
