import pandas as pd
import os
import joblib

from sklearn.ensemble import RandomForestClassifier

# Folder containing CSV files
dataset_path = "dataset"

X = []
y = []

# Read each CSV file
for file in os.listdir(dataset_path):

    if file.endswith(".csv"):

        label = file.replace(".csv", "")

        df = pd.read_csv(dataset_path + "/" + file, header=None)

        for row in df.values:
            X.append(row)
            y.append(label)

print("Total Samples:", len(X))

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Create model folder
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(model, "model/sign_model.pkl")

print("Model Trained Successfully!")