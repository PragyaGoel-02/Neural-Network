import numpy as np
import matplotlib.pyplot as plt

x = 8
lr = 0.1
costs = []

for i in range(20):
    grad = 2*x
    x = x - lr * grad
    cost = x**2
    costs.append(cost)

plt.plot(costs)
plt.title("Cost Reduction")
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.show()