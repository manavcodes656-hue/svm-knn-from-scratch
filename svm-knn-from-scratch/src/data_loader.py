"""Load and validate the Iris dataset."""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "datasets" / "iris.csv"
COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]


def load_iris_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the local Iris CSV and perform basic validation."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download iris.data from the UCI page "
            "and save it as datasets/iris.csv."
        )

    df = pd.read_csv(path, header=None, names=COLUMNS)
    df = df.dropna(how="all").copy()

    for column in COLUMNS[:-1]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    if len(df) != 150:
        raise ValueError(f"Expected 150 complete observations; found {len(df)}.")
    if df["species"].nunique() != 3:
        raise ValueError("Expected exactly 3 species classes in the Iris dataset.")

    return df
