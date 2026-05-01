import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 10, 100)
y1 = x**2
y2 = np.sin(x)

plt.plot(x, y1, label="x^2")
plt.plot(x, y2, label="sin(x)")

plt.legend()
plt.title("Multiple Functions")
plt.grid()

plt.show()