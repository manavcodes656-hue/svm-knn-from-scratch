
# SVM and k-NN Classifiers from Scratch

A machine learning project implementing Support Vector Machine (SVM) and K-Nearest Neighbors (k-NN) algorithms from scratch using Python and NumPy.

The project explores classification, distance metrics, kernel functions, optimization, and model evaluation using the Iris dataset.

## Project Objectives

- Implement k-NN classification without using ready-made ML classifiers.
- Implement a linear SVM using hinge loss and gradient-based optimization.
- Implement kernel-based SVM using Sequential Minimal Optimization (SMO).
- Explore linear, polynomial, and RBF kernels.
- Compare model performance using evaluation metrics.
- Understand the mathematical foundations behind both algorithms.

## Dataset

**Iris Dataset**

- 150 observations
- 4 numerical features
- 3 target classes:
  - Iris-setosa
  - Iris-versicolor
  - Iris-virginica

Features:
- Sepal length
- Sepal width
- Petal length
- Petal width

## Algorithms Implemented

### 1. K-Nearest Neighbors

Implemented components:

- Euclidean distance
- Manhattan distance
- Nearest-neighbor selection
- Majority voting
- KNN classifier
- Optimal K experimentation

### 2. Support Vector Machine

Implemented components:

- Linear SVM
- Hinge loss
- Gradient-based optimization
- Margin calculation
- Support vector identification
- Kernel SVM using SMO
- One-vs-Rest multiclass classification

### 3. Kernel Functions

- Linear kernel
- Polynomial kernel
- Radial Basis Function (RBF) kernel

## Project Structure

```text
svm-knn-from-scratch-starter/
│
├── datasets/
│   └── iris.csv
│
├── experiments/
│   ├── 01_explore_dataset.py
│   ├── 02_test_preprocessing.py
│   ├── 03_test_distances.py
│   ├── 04_test_nearest_neighbors.py
│   ├── 05_test_majority_vote.py
│   ├── 06_test_knn_classifier.py
│   ├── 07_find_optimal_k.py
│   ├── 08_compare_distance_metrics.py
│   ├── 09_test_kernels.py
│   ├── 10_test_linear_svm.py
│   ├── 11_test_svm_margin.py
│   ├── 12_test_kernel_svm.py
│   ├── 13_compare_svm_kernels.py
│   └── 14_test_improved_knn.py
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_knn_implementation.ipynb
│   ├── 03_svm_implementation.ipynb
│   └── 04_model_comparison.ipynb
│
├── results/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── knn.py
│   ├── svm.py
│   ├── kernels.py
│   └── kernel_svm.py
│
├── tests/
│   └── test_models.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/manavcodes656-hue/svm-knn-from-scratch.git
cd svm-knn-from-scratch
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running Experiments

Run individual experiments from the project root:

```bash
python experiments/06_test_knn_classifier.py
python experiments/09_test_kernels.py
python experiments/10_test_linear_svm.py
python experiments/12_test_kernel_svm.py
python experiments/13_compare_svm_kernels.py
```

## Running Automated Tests

```bash
python -m unittest discover -s tests -v
```

## Experimental Results

Observed results from the current Iris experiments:

| Model | Observed Accuracy |
|---|---:|
| k-NN (Euclidean, K=7) | 96.67% |
| Linear SVM | 100% |
| Polynomial Kernel SVM | 100% |
| RBF Kernel SVM | 100% |

Results are based on the project's current experimental splits and are not guarantees of generalization performance.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook
- Git and GitHub

## Learning Outcomes

This project demonstrates practical understanding of:

- Distance-based classification
- Maximum-margin classification
- Kernel methods
- Optimization techniques
- Data preprocessing
- Model evaluation
- Object-oriented implementation of ML algorithms

## Author

**Manav Mistry**

GitHub: https://github.com/manavcodes656-hue
