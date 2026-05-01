import numpy as np

patterns = np.array([[1, -1, 1], [-1, 1, -1]])

weights = np.dot(patterns.T, patterns)
np.fill_diagonal(weights, 0)

print("Weights:\n", weights)