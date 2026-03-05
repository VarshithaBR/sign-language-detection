import pandas as pd

# Load existing dataset
df_existing = pd.read_csv("data/dataset.csv", header=None)

# Load B landmarks
df_B = pd.read_csv("data/B_landmarks.csv", header=None)

# Combine datasets
df_new = pd.concat([df_existing, df_B], ignore_index=True)

# Save updated dataset
df_new.to_csv("data/dataset.csv", index=False, header=False)
print("Dataset updated with B successfully!")