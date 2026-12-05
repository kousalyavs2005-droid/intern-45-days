import numpy as np
import matplotlib.pyplot as plt

# 1. Create a small dataset
X = np.array([[1, 2],
              [2, 3],
              [3, 3],
              [5, 6],
              [6, 7],
              [7, 8]])

y = np.array([0, 0, 0, 1, 1, 1])

# 2. Initialize parameters
weights = np.zeros(2)
bias = 0

learning_rate = 0.1
epochs = 1000

# 3. Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 4. Train the model
for i in range(epochs):

    linear = np.dot(X, weights) + bias
    predictions = sigmoid(linear)

    # Calculate gradients
    dw = np.dot(X.T, (predictions - y)) / len(y)
    db = np.mean(predictions - y)

    # Update weights and bias
    weights -= learning_rate * dw
    bias -= learning_rate * db

# 5. Make predictions
probabilities = sigmoid(np.dot(X, weights) + bias)

predictions = (probabilities >= 0.5).astype(int)

print("Actual Values:", y)
print("Predicted Values:", predictions)

# 6. Plot the decision boundary
plt.figure(figsize=(8, 6))

plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr',
            edgecolors='black', s=100)

x_values = np.linspace(0, 8, 100)

y_values = -(weights[0] * x_values + bias) / weights[1]

plt.plot(x_values, y_values, color='green',
         label='Decision Boundary')

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundary")

plt.legend()
plt.grid()
plt.show()