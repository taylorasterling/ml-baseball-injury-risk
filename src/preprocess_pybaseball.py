from pybaseball import batting_stats
import pandas as pd
import os

RAW_DIR = "data/raw"
PRO_DIR = "data/processed"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PRO_DIR, exist_ok=True)

YEARS = [2018, 2019, 2021, 2022, 2023]

all_dfs = []

for year in YEARS:
    print(f"Downloading batting stats for {year}...")

    df = batting_stats(year)
    df["yearID"] = year

    # Save raw file
    raw_path = os.path.join(RAW_DIR, f"batting_{year}.csv")
    df.to_csv(raw_path, index=False)
    print(f"Saved raw → {raw_path}")

    # Keep only the fields we need
    df = df[["IDfg", "Name", "Age", "G", "PA", "yearID"]]

    all_dfs.append(df)

# Merge all years
df = pd.concat(all_dfs, ignore_index=True)
df = df.sort_values(["IDfg", "yearID"])

# Add previous season stats
df["prev_G"] = df.groupby("IDfg")["G"].shift(1)
df["prev_PA"] = df.groupby("IDfg")["PA"].shift(1)

# Feature deltas
df["delta_G"] = df["G"] - df["prev_G"]
df["delta_PA"] = df["PA"] - df["prev_PA"]

# Injury label definition
def injury_label(row):
    if pd.isna(row["prev_G"]):
        return 0
    if row["delta_G"] < -15:
        return 1
    if row["delta_PA"] < -60:
        return 1
    return 0

df["injury_risk"] = df.apply(injury_label, axis=1)

# Remove rows missing needed data
df = df.dropna(subset=["Age", "prev_G", "prev_PA"])

# Save processed dataset
processed_path = os.path.join(PRO_DIR, "injury_risk_dataset.csv")
df.to_csv(processed_path, index=False)

print("\nSaved processed dataset →", processed_path)
print(df.head())