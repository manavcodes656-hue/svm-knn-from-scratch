
import sys
from pathlib import Path

# Add project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_iris_data, load_digits_data


iris = load_iris_data()
digits = load_digits_data()

print("IRIS DATASET")
print("Shape:", iris.shape)
print("Classes:", iris["species"].nunique())

print("\nDIGITS DATASET")
print("Shape:", digits.shape)
print("Samples:", len(digits))
print("Features:", len(digits.columns) - 1)
print("Classes:", sorted(digits["digit"].unique()))

print("\nAll dataset loader tests passed.")
