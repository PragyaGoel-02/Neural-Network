import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return x * (1 - x)

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

np.random.seed(1)
W1 = np.random.rand(2,2)
W2 = np.random.rand(2,1)

for epoch in range(10000):
    
    hidden = sigmoid(np.dot(X, W1))
    output = sigmoid(np.dot(hidden, W2))

    error = y - output
    d_output = error * sigmoid_deriv(output)
    d_hidden = d_output.dot(W2.T) * sigmoid_deriv(hidden)

    W2 += hidden.T.dot(d_output)
    W1 += X.T.dot(d_hidden)

print("Output:\n", output)