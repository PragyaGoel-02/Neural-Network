import numpy as np

A = np.random.randint(1, 10, (3,3))
B = np.random.randint(1, 10, (3,3))

print("Matrix A:\n", A)
print("Matrix B:\n", B)

C = np.dot(A, B)

eigen_values, eigen_vectors = np.linalg.eig(A)

print("A * B:\n", C)
print("Eigen Values:", eigen_values)