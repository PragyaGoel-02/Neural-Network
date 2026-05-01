from scipy.optimize import minimize

def func(x):
    return x**2 + 5*x + 6

result = minimize(func, x0=0)

print("Minimum Value:", result.fun)
print("At x =", result.x)