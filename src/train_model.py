import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_PATH = "data/processed/injury_risk_dataset.csv"
MODEL_PATH = "models/injury_risk_model.joblib"

# -------------------------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

# Features we'll use for the model
FEATURES = [
    "Age",
    "G",
    "PA",
    "prev_G",
    "prev_PA",
    "delta_G",
    "delta_PA",
]

TARGET = "injury_risk"

# Drop any rows missing required columns
df = df.dropna(subset=FEATURES + [TARGET])

X = df[FEATURES]
y = df[TARGET]

# -------------------------------------------------------------------
# 2. TRAIN / TEST SPLIT
# -------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------------------------------------------
# 3. MODEL
# -------------------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -------------------------------------------------------------------
# 4. EVALUATION
# -------------------------------------------------------------------
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Plot confusion matrix
plt.figure(figsize=(5, 4))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0, 1], ["Pred 0", "Pred 1"])
plt.yticks([0, 1], ["True 0", "True 1"])

# Label each cell
thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > thresh else "black",
        )

plt.tight_layout()
os.makedirs("models", exist_ok=True)
conf_path = os.path.join("models", "confusion_matrix.png")
plt.savefig(conf_path)
plt.close()
print(f"\nSaved confusion matrix → {conf_path}")

# -------------------------------------------------------------------
# 5. SAVE MODEL
# -------------------------------------------------------------------
artifact = {
    "model": model,
    "features": FEATURES,
}
joblib.dump(artifact, MODEL_PATH)
print(f"Saved model → {MODEL_PATH}")