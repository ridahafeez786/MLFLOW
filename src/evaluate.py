import pandas as pd
import pickle
import json
import os
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
 
 
def evaluate():
    # Load test data
    test_df = pd.read_csv("data/processed/test.csv")
    X_test = test_df.drop("target", axis=1)
    y_test = test_df["target"]
 
    # Load model
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)
 
    # Predict
    y_pred = model.predict(X_test)
 
    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred, average="weighted"),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
    }
 
    # Save metrics locally
    os.makedirs("models", exist_ok=True)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
 
    print("Evaluation metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
 
 
if __name__ == "__main__":
    evaluate()