from sklearn.ensemble import IsolationForest

def get_model():
    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42
    )
    return model
