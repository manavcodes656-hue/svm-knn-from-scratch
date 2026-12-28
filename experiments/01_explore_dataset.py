"""First project experiment: inspect the Iris dataset (without this code there is no initialization for exploring the dataset )."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_iris_data  # noqa: E402

def main() -> None:
    df = load_iris_data()
    print("\nFIRST FIVE ROWS")
    print(df.head().to_string(index=False))

    print("\nDATASET SHAPE")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\nMISSING VALUES")
    print(df.isna().sum().to_string())

    print("\nCLASS DISTRIBUTION")
    print(df["species"].value_counts().sort_index().to_string())

    print("\nFEATURE SUMMARY")
    print(df.describe().round(2).to_string())
    
if __name__ == "__main__":
    main()
