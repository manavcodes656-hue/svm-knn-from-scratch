
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from src.knn import euclidean_distance, manhattan_distance

flower_a = np.array([5.1, 3.5, 1.4, 0.2])
flower_b = np.array([4.9, 3.0, 1.4, 0.2])

euclidean = euclidean_distance(flower_a, flower_b)
manhattan = manhattan_distance(flower_a, flower_b)

print("Euclidean Distance:", round(euclidean, 4))
print("Manhattan Distance:", round(manhattan, 4))
