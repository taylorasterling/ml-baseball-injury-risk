- MLB Injury Risk Prediction (2018–2023)

Machine Learning project that predicts injury risk in MLB hitters using historical player workload data from pybaseball. The model analyzes changes in games played, plate appearances, and year-to-year workload drop to estimate whether a player is likely to experience an injury-related decline in availability.

This project demonstrates:

Data collection using pybaseball

Automated feature engineering

Injury-risk label creation based on workload deltas

Building and evaluating a Random Forest classifier

Saving and loading ML models for real-time use

- Project Structure
ml-baseball-injury-risk/
│
├── data/
│   ├── raw/                  # Raw MLB batting data downloaded from pybaseball
│   └── processed/            # Final dataset used for training
│
├── models/
│   ├── injury_risk_model.joblib
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── src/
│   ├── preprocess_pybaseball.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── debug_pybaseball.py
│
└── README.md

- Dataset Overview

This project uses MLB player batting data from the following seasons:

2018, 2019, 2021, 2022, 2023
(2020 excluded due to COVID-shortened season)

Data is loaded via:

from pybaseball import batting_stats
batting_stats(2023)


Each season is stored in:

data/raw/batting_YYYY.csv

Features used in modeling:
Feature	Description
Age	Player age
G	Games played in the season
PA	Plate appearances
prev_G	Previous-year games
prev_PA	Previous-year plate appearances
delta_G	Year-to-year change in G
delta_PA	Year-to-year change in PA

- Injury Risk Label Definition

Injury risk is approximated using workload drop:

A player is labeled injury_risk = 1 if:

delta_G < -15     # missed ~2+ weeks worth of games
OR
delta_PA < -60    # missed ~15–20+ games worth of plate appearances


Otherwise:

injury_risk = 0


This heuristic captures real-world reductions in player availability due to common MLB injuries.


- Modeling Approach
Model Used: Random Forest Classifier

Random Forest handles:

nonlinear relationships

workload interactions

missing data patterns

imbalanced classes (with class_weight="balanced")

Training Files

src/train_model.py — trains the model and generates evaluation plots

Saved model:

models/injury_risk_model.joblib

- Model Performance

Example confusion matrix from training:

               Pred 0     Pred 1
True 0           57         0
True 1            1        15


This means:

57 true negatives

15 true positives

1 false negative

0 false positives

The model is effective at identifying injury patterns without over-predicting injuries.

Generated images:

models/confusion_matrix.png
models/feature_importance.png

- How to Run the Project
1️⃣ Install dependencies
pip install pybaseball pandas scikit-learn joblib matplotlib numpy

2️⃣ Preprocess Data (download MLB stats)
python src/preprocess_pybaseball.py


This generates:

data/raw/batting_2018.csv
...
data/processed/injury_risk_dataset.csv

3️⃣ Train the Model
python src/train_model.py


Outputs:

models/injury_risk_model.joblib
models/confusion_matrix.png
models/feature_importance.png

4️⃣ Evaluate or Demo Prediction
python src/evaluate.py


Predicts sample players and displays feature importances.

- Future Enhancements

Planned improvements for version 2.0:

 Add pitcher injury model (innings, pitch velocity, spin rate)

 Include Statcast data (sprint speed, hard-hit rate)

 Integrate actual injury transaction logs

 Hyperparameter optimization (GridSearchCV)

 Build a Streamlit dashboard for real-time predictions

 Deploy model as API endpoint