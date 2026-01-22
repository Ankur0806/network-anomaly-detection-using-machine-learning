import pandas as pd
from src.preprocessing import preprocess_data
from src.train import train_model
from src.visualize import visualize_data

# Load data
df = pd.read_csv("data/nsl_kdd.csv")
print("📊 Dataset Loaded:", df.shape)

# Preprocess
X = preprocess_data(df)
print("⚙ Data Preprocessed")

# Train model
train_model(X)

# Visualize
visualize_data(X)
