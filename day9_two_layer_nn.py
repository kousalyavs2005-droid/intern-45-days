"""
Day 9: 2-layer neural network from scratch in NumPy
Architecture: input (2) -> hidden (tanh, n_h units) -> output (sigmoid, 1 unit)
Task: binary classification on a non-linear "flower" dataset
Notation follows Andrew Ng's Deep Learning course: X is (n_x, m), Y is (1, m)
"""

import numpy as np


# ---------- Data ----------
def make_flower_dataset(m=400, seed=1):
    """Two-class petal-shaped dataset that logistic regression can't separate."""
    rng = np.random.default_rng(seed)
    N = m // 2
    X = np.zeros((m, 2))
    Y = np.zeros((m, 1), dtype=int)
    a = 4  # max ray length
    for j in range(2):
        ix = range(N * j, N * (j + 1))
        t = np.linspace(j * 3.12, (j + 1) * 3.12, N) + rng.normal(0, 0.2, N)
        r = a * np.sin(4 * t) + rng.normal(0, 0.2, N)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        Y[ix] = j
    return X.T, Y.T  # shapes (2, m), (1, m)


# ---------- Helpers ----------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def initialize_parameters(n_x, n_h, n_y, seed=2):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.standard_normal((n_h, n_x)) * 0.01,  # small random weights break symmetry
        "b1": np.zeros((n_h, 1)),
        "W2": rng.standard_normal((n_y, n_h)) * 0.01,
        "b2": np.zeros((n_y, 1)),
    }


# ---------- Forward pass ----------
def forward_propagation(X, params):
    Z1 = params["W1"] @ X + params["b1"]   # (n_h, m)
    A1 = np.tanh(Z1)
    Z2 = params["W2"] @ A1 + params["b2"]  # (1, m)
    A2 = sigmoid(Z2)
    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2, cache


def compute_cost(A2, Y):
    m = Y.shape[1]
    eps = 1e-8  # avoid log(0)
    cost = -np.sum(Y * np.log(A2 + eps) + (1 - Y) * np.log(1 - A2 + eps)) / m
    return float(cost)


# ---------- Backpropagation ----------
def backward_propagation(X, Y, params, cache):
    m = X.shape[1]
    A1, A2 = cache["A1"], cache["A2"]

    dZ2 = A2 - Y                                        # (1, m)
    dW2 = (dZ2 @ A1.T) / m                              # (1, n_h)
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m        # (1, 1)

    dZ1 = (params["W2"].T @ dZ2) * (1 - A1 ** 2)        # tanh'(z) = 1 - a^2
    dW1 = (dZ1 @ X.T) / m                               # (n_h, n_x)
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m        # (n_h, 1)

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


def update_parameters(params, grads, lr):
    for key in ("W1", "b1", "W2", "b2"):
        params[key] -= lr * grads["d" + key]
    return params


# ---------- Gradient check (verifies backprop is correct) ----------
def gradient_check(X, Y, params, eps=1e-7):
    _, cache = forward_propagation(X, params)
    grads = backward_propagation(X, Y, params, cache)
    analytic, numeric = [], []
    for key in ("W1", "b1", "W2", "b2"):
        it = np.nditer(params[key], flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = params[key][idx]
            params[key][idx] = old + eps
            plus = compute_cost(forward_propagation(X, params)[0], Y)
            params[key][idx] = old - eps
            minus = compute_cost(forward_propagation(X, params)[0], Y)
            params[key][idx] = old
            numeric.append((plus - minus) / (2 * eps))
            analytic.append(grads["d" + key][idx])
    analytic, numeric = np.array(analytic), np.array(numeric)
    return np.linalg.norm(analytic - numeric) / (np.linalg.norm(analytic) + np.linalg.norm(numeric))


# ---------- Training ----------
def train(X, Y, n_h=4, lr=1.2, iterations=10000, print_every=1000):
    params = initialize_parameters(X.shape[0], n_h, Y.shape[0])
    for i in range(iterations):
        A2, cache = forward_propagation(X, params)
        cost = compute_cost(A2, Y)
        grads = backward_propagation(X, Y, params, cache)
        params = update_parameters(params, grads, lr)
        if print_every and i % print_every == 0:
            print(f"Iteration {i:5d} | cost = {cost:.4f}")
    return params


def predict(X, params):
    A2, _ = forward_propagation(X, params)
    return (A2 > 0.5).astype(int)


if __name__ == "__main__":
    X, Y = make_flower_dataset()
    print(f"X shape: {X.shape}, Y shape: {Y.shape}")

    # 1. Verify backprop on a small subset
    test_params = initialize_parameters(2, 4, 1)
    test_params["W1"] *= 100  # larger weights so gradients aren't tiny
    test_params["W2"] *= 100
    diff = gradient_check(X[:, :20], Y[:, :20], test_params)
    print(f"Gradient check difference: {diff:.2e} -> {'OK' if diff < 1e-6 else 'CHECK BACKPROP'}\n")

    # 2. Train and evaluate
    params = train(X, Y)
    acc = np.mean(predict(X, params) == Y) * 100
    print(f"\nTraining accuracy: {acc:.1f}%")

    # 3. Effect of hidden layer size
    print("\nHidden units vs accuracy:")
    for n_h in (1, 2, 4, 10, 20):
        p = train(X, Y, n_h=n_h, iterations=5000, print_every=None)
        print(f"  n_h = {n_h:2d} -> {np.mean(predict(X, p) == Y) * 100:.1f}%")