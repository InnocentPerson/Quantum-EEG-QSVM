import pandas as pd
from scipy.io import arff

# CHANGE THIS PATH if your .arff file is in a different folder
arff_file_path = "EEG Eye State.arff"

# Load ARFF file
data, meta = arff.loadarff(arff_file_path)

# Convert to DataFrame
df = pd.DataFrame(data)

# Decode byte strings (important step)
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].str.decode("utf-8")

# Save as CSV
df.to_csv("EEG_Eye_State.csv", index=False)

print("Conversion successful! EEG_Eye_State.csv created.")
