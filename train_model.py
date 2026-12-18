from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# 1. Load dataset
DATASET_PATH = Path("data/combined_gestures.csv")
MODEL_PATH = Path("models/gesture_model.pkl")

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)


# 2. Validate dataset
feature_columns = [f"feature_{i}" for i in range(63)]

if df.shape[1] != 64:
    raise ValueError("Expected 63 features and 1 label.")

if df.isnull().values.any():
    raise ValueError("Dataset contains missing values.")

if not np.isfinite(df[feature_columns].to_numpy(dtype=np.float32)).all():
    raise ValueError("Dataset contains invalid numerical values.")

if not df["label"].isin(range(6)).all():
    raise ValueError("Unexpected gesture labels.")


# 3. Separate features and labels
X = df[feature_columns].to_numpy(dtype=np.float32)
y = df["label"].to_numpy(dtype=np.int64)

print("Feature matrix:", X.shape)
print("Label vector:", y.shape)

print("\nSamples per gesture:")
print(df["label"].value_counts().sort_index())


# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# 5. Initialise classifier
model = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)


# 6. Train model
print("\nTraining model...")

model.fit(X_train, y_train)

print("Training complete.")


# 7. Make predictions
y_pred = model.predict(X_test)


# 8. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel accuracy: {accuracy * 100:.2f}%")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3, 4, 5],
        target_names=[
            "Zero", "One", "Two",
            "Three", "Four", "Five"
        ],
        zero_division=0
    )
)


# 9. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=range(6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(6)
)

display.plot(cmap="Blues")
plt.title("Hand Gesture Recognition")
plt.tight_layout()
plt.show()


# 10. Save trained model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")
