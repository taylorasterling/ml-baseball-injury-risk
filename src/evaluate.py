import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_PATH = "models/injury_risk_model.joblib"

# -------------------------------------------------------------------
# 1. LOAD MODEL
# -------------------------------------------------------------------
artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
features = artifact["features"]

print("Loaded model.")
print("Features used:", features)

# -------------------------------------------------------------------
# 2. FEATURE IMPORTANCE PLOT
# -------------------------------------------------------------------
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

sorted_features = [features[i] for i in indices]
sorted_importances = importances[indices]

plt.figure(figsize=(7, 5))
plt.barh(sorted_features, sorted_importances)
plt.gca().invert_yaxis()
plt.title("Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()

feat_imp_path = os.path.join("models", "feature_importance.png")
plt.savefig(feat_imp_path)
plt.close()
print(f"Saved feature importance plot → {feat_imp_path}")

# -------------------------------------------------------------------
# 3. EXAMPLE PREDICTION
# -------------------------------------------------------------------
# Example: a player who used to play a lot, now plays less
example_player = {
    "Age": 28,
    "G": 90,        # current games
    "PA": 350,      # current plate appearances
    "prev_G": 150,  # previous season games
    "prev_PA": 620, # previous season plate appearances
    "delta_G": 90 - 150,
    "delta_PA": 350 - 620,
}

df_example = pd.DataFrame([example_player], columns=features)

pred_class = model.predict(df_example)[0]
pred_proba = model.predict_proba(df_example)[0][1]

print("\n=== Example Player ===")
for k, v in example_player.items():
    print(f"{k}: {v}")

print("\nPredicted injury risk class:", int(pred_class))
print("Predicted probability of injury risk:", float(pred_proba))