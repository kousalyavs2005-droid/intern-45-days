import numpy as np
import matplotlib.pyplot as plt

# Data: y = 4x + 7 + noise
rng = np.random.default_rng(0)
x = rng.random(100)
y = 4 * x + 7 + rng.normal(0, 0.3, 100)

w, b, lr = 0.0, 0.0, 0.1
costs = []

for _ in range(500):
    error = (w * x + b) - y
    costs.append((error ** 2).mean() / 2)
    w -= lr * (error * x).mean()
    b -= lr * error.mean()

print(f"w = {w:.2f}, b = {b:.2f}")

plt.plot(costs)
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.show()