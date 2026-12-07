import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# 1. Three toy datasets
datasets = {
    "Linear blobs": make_blobs(n_samples=300, centers=2, cluster_std=1.5, random_state=42),
    "Moons": make_moons(n_samples=300, noise=0.2, random_state=42),
    "Circles": make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=42),
}

# 2. Three kernels
kernels = {
    "linear": SVC(kernel="linear", C=1),
    "poly": SVC(kernel="poly", degree=3, C=1),
    "rbf": SVC(kernel="rbf", gamma="scale", C=1),
}

fig, axes = plt.subplots(len(datasets), len(kernels), figsize=(12, 10))

print(f"{'Dataset':<14}{'Kernel':<9}{'Test accuracy'}")

for row, (data_name, (X, y)) in enumerate(datasets.items()):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # grid for drawing decision boundaries
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200),
        np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 200),
    )

    for col, (kernel_name, model) in enumerate(kernels.items()):
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        print(f"{data_name:<14}{kernel_name:<9}{acc:.3f}")

        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax = axes[row, col]
        ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=20)
        ax.set_title(f"{data_name} | {kernel_name} | acc={acc:.2f}")

plt.tight_layout()
plt.savefig("day5_svm_kernels.png")
plt.show()