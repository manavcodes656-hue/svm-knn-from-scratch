
import gzip
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "datasets" / "digits.csv.gz"
OUTPUT_PATH = PROJECT_ROOT / "datasets" / "digits.csv"

if not SOURCE_PATH.exists():
    raise FileNotFoundError("Download digits.csv.gz first.")

with gzip.open(SOURCE_PATH, "rt") as file:
    df = pd.read_csv(file, header=None)

if df.shape != (1797, 65):
    raise ValueError(f"Unexpected dataset shape: {df.shape}")

columns = [f"pixel_{i}" for i in range(64)] + ["digit"]
df.columns = columns

df["digit"] = df["digit"].astype(int)

if sorted(df["digit"].unique()) != list(range(10)):
    raise ValueError("Expected digit classes 0 through 9.")

df.to_csv(OUTPUT_PATH, index=False)

print("Digits dataset prepared successfully.")
print("Samples:", len(df))
print("Features:", len(df.columns) - 1)
print("Classes:", sorted(df["digit"].unique()))
print("Saved to:", OUTPUT_PATH)
print("\nClass distribution:")
print(df["digit"].value_counts().sort_index())
