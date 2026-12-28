# SVM and k-NN Classifiers from Scratch

A learning-focused implementation of Support Vector Machines (SVM) and k-Nearest Neighbors (k-NN) using Python and NumPy. The core classification algorithms will be implemented manually; high-level classifier implementations such as `sklearn.svm.SVC` and `sklearn.neighbors.KNeighborsClassifier` will not be used.

## Project goals

- Implement k-NN with Euclidean and Manhattan distances.
- Select k using a validation-error curve (an elbow-style comparison).
- Implement SVM with linear, polynomial, and RBF kernels.
- Evaluate and compare both algorithms using manually computed metrics and visualizations.
- Explain the mathematics and design decisions in the documentation.

## Dataset

We use the Iris dataset from the UCI Machine Learning Repository. It contains 150 observations, four numeric measurements (sepal length, sepal width, petal length, petal width), and three species classes. The dataset has 50 observations per class and no missing values according to UCI.

Source: Fisher, R. (1936). *Iris*. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76

Download the `iris.data` file from https://archive.ics.uci.edu/dataset/53/iris and save it as `datasets/iris.csv`. The file is headerless and comma-separated; the loader assigns the column names.

## Setup

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and inspect the dataset:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python experiments/01_explore_dataset.py
```

## Repository layout

```text
svm-knn-from-scratch/
├── datasets/       # Raw dataset
├── notebooks/      # Exploratory notebook(s)
├── src/            # Reusable implementation modules
├── experiments/    # Runnable experiments
├── results/plots/  # Generated charts
├── tests/          # Unit tests
├── requirements.txt
└── README.md
```

## Implementation policy

NumPy, Pandas, Matplotlib, and Seaborn may be used for numerical operations, data handling, and visualization. The SVM and k-NN training/prediction logic will be implemented by us. We will also implement the train/test split and evaluation metrics ourselves to keep the project focused on understanding the algorithms.
