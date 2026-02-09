import pandas as pd

INPUT_CSV = "data/combined_labels.csv"
OUTPUT_CSV = "data/combined_labels_balanced.csv"

df = pd.read_csv(INPUT_CSV)

# Find minimum count
min_count = df["label"].value_counts().min()

balanced_df = (
    df.groupby("label", group_keys=False)
      .apply(lambda x: x.sample(min_count, random_state=42))
)

balanced_df.to_csv(OUTPUT_CSV, index=False)

print("Balanced CSV created:", OUTPUT_CSV)
print(balanced_df["label"].value_counts())
