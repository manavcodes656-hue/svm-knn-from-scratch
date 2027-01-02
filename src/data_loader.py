
"""Load and validate the Iris and Digits datasets."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IRIS_DATA_PATH = PROJECT_ROOT / "datasets" / "iris.csv"
DIGITS_DATA_PATH = PROJECT_ROOT / "datasets" / "digits.csv"

IRIS_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]

DIGITS_COLUMNS = [
    *[f"pixel_{i}" for i in range(64)],
    "digit",
]


def load_iris_data(path: Path = IRIS_DATA_PATH) -> pd.DataFrame:
    """Read and validate the local Iris dataset."""

    if not path.exists():
        raise FileNotFoundError(f"Iris dataset not found: {path}")

    df = pd.read_csv(path, header=None, names=IRIS_COLUMNS)
    df = df.dropna(how="all").copy()

    for column in IRIS_COLUMNS[:-1]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    if len(df) != 150:
        raise ValueError(
            f"Expected 150 complete Iris observations; found {len(df)}."
        )

    if df["species"].nunique() != 3:
        raise ValueError("Expected exactly 3 Iris species classes.")

    return df


def load_digits_data(path: Path = DIGITS_DATA_PATH) -> pd.DataFrame:
    """Read and validate the local Digits dataset."""

    if not path.exists():
        raise FileNotFoundError(f"Digits dataset not found: {path}")

    df = pd.read_csv(path)

    if list(df.columns) != DIGITS_COLUMNS:
        raise ValueError(
            "Digits dataset must contain 64 pixel columns and one digit column."
        )

    if df.shape != (1797, 65):
        raise ValueError(
            f"Expected Digits dataset shape (1797, 65); found {df.shape}."
        )

    for column in DIGITS_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df.isna().any().any():
        raise ValueError("Digits dataset contains missing or invalid values.")

    pixel_columns = DIGITS_COLUMNS[:-1]

    if not df[pixel_columns].apply(
        lambda column: column.between(0, 16).all()
    ).all():
        raise ValueError("Pixel values must be between 0 and 16.")

    if not df["digit"].isin(range(10)).all():
        raise ValueError("Digit labels must be integers from 0 to 9.")

    if not (df["digit"] % 1 == 0).all():
        raise ValueError("Digit labels must be integers.")

    df["digit"] = df["digit"].astype(int)

    if df["digit"].nunique() != 10:
        raise ValueError("Expected exactly 10 digit classes.")

    return df
