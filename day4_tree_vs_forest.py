import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
X, y = load_breast_cancer(return_X_y=True)

# 2. Train / validation / test split (60 / 20 / 20)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)  # 0.25 of the remaining 80% = 20% of total

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# 3. Models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

# 4. Validation scores (fit on train, check on val)
for name, model in models.items():
    model.fit(X_train, y_train)
    val_acc = accuracy_score(y_val, model.predict(X_val))
    print(f"{name} validation accuracy: {val_acc:.3f}")

# 5. 5-fold cross-validation on train+val data (test set stays untouched)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    scores = cross_val_score(model, X_temp, y_temp, cv=cv)
    print(f"{name} CV accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")

# 6. Final test evaluation (only once, at the end)
for name, model in models.items():
    model.fit(X_temp, y_temp)
    preds = model.predict(X_test)
    print(f"\n{name} test accuracy: {accuracy_score(y_test, preds):.3f}")
    print(classification_report(y_test, preds))