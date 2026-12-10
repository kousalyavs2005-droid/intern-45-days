"""
Day 7: Error Analysis - Bias vs Variance Diagnosis and Model Improvement

Dataset: Breast Cancer Wisconsin (Diagnostic), loaded from scikit-learn.
Models: Decision Tree and Random Forest.
Workflow: 60/20/20 split, validation-based diagnosis, error analysis,
regularized Decision Tree improvement, and one final test evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

RANDOM_STATE = 42


def accuracy_summary(name, model, X_train, y_train, X_val, y_val):
    """Print training/validation accuracy and their gap."""
    train_accuracy = accuracy_score(y_train, model.predict(X_train))
    val_accuracy = accuracy_score(y_val, model.predict(X_val))
    gap = train_accuracy - val_accuracy

    print(f"\n{name}")
    print(f"Training accuracy:   {train_accuracy:.3f}")
    print(f"Validation accuracy: {val_accuracy:.3f}")
    print(f"Train-validation gap: {gap:.3f}")
    return train_accuracy, val_accuracy, gap


def diagnose_bias_variance(train_accuracy, val_accuracy, gap):
    """
    Simple heuristic for learning diagnosis.
    Thresholds are guidelines, not universal statistical rules.
    """
    if train_accuracy < 0.80 and val_accuracy < 0.80:
        return "Possible high bias (underfitting)"
    if gap > 0.10:
        return "Possible high variance (overfitting)"
    return "No strong warning from this simple check"


def main():
    # 1. Load dataset
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target
    feature_names = cancer.feature_names

    print("Dataset loaded successfully.")
    print("Feature matrix shape:", X.shape)
    print("Target names:", cancer.target_names)

    # 2. Split data into train/validation/test = 60/20/20
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp,
        random_state=RANDOM_STATE
    )

    print(
        f"\nTrain: {len(X_train)} ({len(X_train)/len(X):.0%})"
        f"\nValidation: {len(X_val)} ({len(X_val)/len(X):.0%})"
        f"\nTest: {len(X_test)} ({len(X_test)/len(X):.0%})"
    )

    # 3. Train Day 4 baseline models on training data only
    baseline_models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
    }

    baseline_results = {}
    fitted_models = {}

    print("\n========== BASELINE MODEL PERFORMANCE ==========")
    for name, model in baseline_models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        baseline_results[name] = accuracy_summary(
            name, model, X_train, y_train, X_val, y_val
        )
        train_acc, val_acc, gap = baseline_results[name]
        print("Diagnosis:", diagnose_bias_variance(train_acc, val_acc, gap))

    # 4. Cross-validation on development data (train + validation).
    # The test set remains untouched.
    print("\n========== 5-FOLD CROSS-VALIDATION ==========")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for name, model in baseline_models.items():
        scores = cross_val_score(model, X_temp, y_temp, cv=cv, scoring="accuracy")
        print(f"{name}: {scores.mean():.3f} (+/- {scores.std():.3f})")

    # 5. Select baseline model using validation accuracy (not test accuracy).
    selected_name = max(
        baseline_results, key=lambda model_name: baseline_results[model_name][1]
    )
    selected_baseline = fitted_models[selected_name]
    print(f"\nSelected baseline based on validation accuracy: {selected_name}")

    # 6. Error analysis for selected baseline on validation data
    val_predictions = selected_baseline.predict(X_val)
    wrong_indices = np.flatnonzero(val_predictions != y_val)

    print("\n========== VALIDATION ERROR ANALYSIS ==========")
    print("Number of incorrect validation predictions:", len(wrong_indices))
    print("Validation accuracy:", f"{accuracy_score(y_val, val_predictions):.3f}")

    error_table = pd.DataFrame(
        X_val[wrong_indices], columns=feature_names
    )
    error_table.insert(0, "actual_label", y_val[wrong_indices])
    error_table.insert(1, "predicted_label", val_predictions[wrong_indices])
    error_table.insert(
        2, "actual_class",
        [cancer.target_names[i] for i in y_val[wrong_indices]]
    )
    error_table.insert(
        3, "predicted_class",
        [cancer.target_names[i] for i in val_predictions[wrong_indices]]
    )
    if error_table.empty:
        print("No incorrect validation predictions for the selected baseline.")
    else:
        print(error_table[[
            "actual_label", "predicted_label", "actual_class", "predicted_class"
        ]].to_string(index=False))
        error_table.to_csv("validation_misclassifications.csv", index=False)
        print("Saved detailed errors to validation_misclassifications.csv")

    # Confusion matrix for baseline validation predictions
    ConfusionMatrixDisplay.from_predictions(
        y_val, val_predictions,
        display_labels=cancer.target_names,
        cmap="Blues",
        values_format="d"
    )
    plt.title(f"Validation Confusion Matrix - {selected_name}")
    plt.tight_layout()
    plt.savefig("baseline_confusion_matrix.png", dpi=150)
    plt.show()

    # 7. Fix one possible issue: control Decision Tree complexity.
    # This is a regularized tree; validation data is used to compare it.
    improved_model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=5,
        random_state=RANDOM_STATE
    )
    improved_model.fit(X_train, y_train)

    improved_train_acc = accuracy_score(y_train, improved_model.predict(X_train))
    improved_val_predictions = improved_model.predict(X_val)
    improved_val_acc = accuracy_score(y_val, improved_val_predictions)
    improved_gap = improved_train_acc - improved_val_acc

    print("\n========== AFTER IMPROVEMENT ==========")
    print("Improvement: limit tree depth and require at least 5 samples per leaf.")
    print(f"Improved training accuracy:   {improved_train_acc:.3f}")
    print(f"Improved validation accuracy: {improved_val_acc:.3f}")
    print(f"Improved train-validation gap: {improved_gap:.3f}")
    print("Diagnosis:", diagnose_bias_variance(
        improved_train_acc, improved_val_acc, improved_gap
    ))

    # Compare the selected baseline with the improved Decision Tree.
    comparison = pd.DataFrame({
        "Model": [f"Baseline {selected_name}", "Regularized Decision Tree"],
        "Training accuracy": [
            baseline_results[selected_name][0], improved_train_acc
        ],
        "Validation accuracy": [
            baseline_results[selected_name][1], improved_val_acc
        ],
        "Train-validation gap": [
            baseline_results[selected_name][2], improved_gap
        ],
    })
    print("\n", comparison.to_string(index=False))

    comparison.set_index("Model")[[
        "Training accuracy", "Validation accuracy"
    ]].plot(kind="bar", ylim=(0, 1), figsize=(8, 5))
    plt.ylabel("Accuracy")
    plt.title("Before vs After: Validation Performance")
    plt.xticks(rotation=10, ha="right")
    plt.tight_layout()
    plt.savefig("before_after_comparison.png", dpi=150)
    plt.show()

    # 8. Choose the model with better validation accuracy.
    # This decision is made before touching the test set.
    if improved_val_acc >= baseline_results[selected_name][1]:
        final_model = improved_model
        final_model_name = "Regularized Decision Tree"
    else:
        final_model = DecisionTreeClassifier(random_state=RANDOM_STATE) \
            if selected_name == "Decision Tree" else RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_STATE
            )
        final_model_name = f"Baseline {selected_name}"
        # Refit chosen baseline on all development data.
        final_model.fit(X_temp, y_temp)

    # Refit improved model on all development data if it was selected.
    if final_model_name == "Regularized Decision Tree":
        final_model.fit(X_temp, y_temp)

    # 9. Final test evaluation - only once, after model choice.
    test_predictions = final_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)

    print("\n========== FINAL TEST EVALUATION ==========")
    print("Final model:", final_model_name)
    print(f"Test accuracy: {test_accuracy:.3f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, test_predictions, target_names=cancer.target_names
    ))

    ConfusionMatrixDisplay.from_predictions(
        y_test, test_predictions,
        display_labels=cancer.target_names,
        cmap="Greens",
        values_format="d"
    )
    plt.title(f"Final Test Confusion Matrix - {final_model_name}")
    plt.tight_layout()
    plt.savefig("final_test_confusion_matrix.png", dpi=150)
    plt.show()

    print("\nProject completed.")
    print("Generated files: baseline_confusion_matrix.png, "
          "before_after_comparison.png, final_test_confusion_matrix.png")
    print("If validation errors existed, also see validation_misclassifications.csv.")


if __name__ == "__main__":
    main()
