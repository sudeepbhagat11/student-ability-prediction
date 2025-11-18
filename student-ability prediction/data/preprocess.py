import pandas as pd
import numpy as np
import torch

def data_import(data_path="data_5000.xlsx"):
    # Load dataset
    df = pd.read_excel(data_path)
    
    # Fill any missing values
    df = df.fillna(0)

    # Drop ID and column "20"
    df = df.drop(columns=["ID", 20])

    # Compute median slope
    median_slope = np.median(df["slope"].tolist())

    # Make sure numeric columns are ints
    df = df.astype(int)

    # Create labels: 1 = high performance, 0 = low performance
    df["labels"] = ((df["percentile"] > 25) & (df["slope"] > median_slope)).astype(int)

    # Extract labels
    labels = df["labels"].to_numpy()

    # Remove labels + slope + percentile (not used as input features)
    df = df.drop(columns=["labels", "slope", "percentile"])

    # Convert to numpy (final feature matrix)
    data = df.to_numpy()

    print("Data shape:", data.shape)
    print("Labels shape:", labels.shape)

    return data, labels


# -----------------------------
# ADD THIS SO THE CODE RUNS !!!
# -----------------------------
if __name__ == "__main__":
    X, y = data_import("data_5000.xlsx")
