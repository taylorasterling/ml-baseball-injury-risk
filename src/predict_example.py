import joblib
import pandas as pd
import os

MODEL_PATH = "models/injury_risk_model.joblib"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            f"Make sure you have trained the model with train_model.py"
        )
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]
    return model, features

def get_user_input(features):
    """
    Ask the user for feature values in the terminal.
    Features expected: Age, G, PA, prev_G, prev_PA, delta_G, delta_PA
    """
    print("\nEnter player stats for prediction:")
    print("(Press Enter to use the default example for any field.)\n")

    # Default example (you can tweak these)
    defaults = {
        "Age": 28,
        "G": 90,
        "PA": 350,
        "prev_G": 150,
        "prev_PA": 620,
    }
    # Compute deltas if needed
    defaults["delta_G"] = defaults["G"] - defaults["prev_G"]
    defaults["delta_PA"] = defaults["PA"] - defaults["prev_PA"]

    data = {}
    for feat in features:
        default_val = defaults.get(feat, 0)
        raw = input(f"{feat} (default={default_val}): ").strip()
        if raw == "":
            val = default_val
        else:
            try:
                val = float(raw)
            except ValueError:
                print(f"Invalid input for {feat}, using default={default_val}")
                val = default_val
        data[feat] = val

    return pd.DataFrame([data], columns=features)

def main():
    print("=== MLB Injury Risk Predictor ===")

    try:
        model, features = load_model()
    except FileNotFoundError as e:
        print(e)
        return

    print("\nModel loaded successfully.")
    print("Features used by the model:", features)

    # Get input from user
    df_example = get_user_input(features)

    print("\nInput to model:")
    print(df_example)

    # Predict
    pred_class = model.predict(df_example)[0]
    pred_proba = model.predict_proba(df_example)[0][1]

    print("\n=== Prediction Result ===")
    print(f"Injury risk class: {int(pred_class)}  (0 = low risk, 1 = high risk)")
    print(f"Estimated injury risk probability: {pred_proba:.3f}")

    if pred_class == 1:
        print("\nInterpretation: This player is flagged as HIGHER injury risk\n"
              "based on their workload change and previous season usage.")
    else:
        print("\nInterpretation: This player is NOT flagged as high injury risk\n"
              "based on the current workload pattern.")

if __name__ == "__main__":
    main()
