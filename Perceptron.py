import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,0,0,1])  # AND gate

weights = np.random.rand(2)
bias = 0
lr = 0.1

def step(x):
    return 1 if x >= 0 else 0

for epoch in range(20):
    for i in range(len(X)):
        z = np.dot(X[i], weights) + bias
        pred = step(z)
        error = y[i] - pred

        weights += lr * error * X[i]
        bias += lr * error

correct = 0
for i in range(len(X)):
    pred = step(np.dot(X[i], weights) + bias)
    if pred == y[i]:
        correct += 1

print("Accuracy:", correct/len(X))