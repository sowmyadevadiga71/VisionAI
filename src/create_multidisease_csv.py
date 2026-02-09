import os
import pandas as pd

APTOS_CSV = "data/raw/aptos/train_1.csv"
APTOS_IMG_DIR = "data/raw/aptos/train_images/train_images"
EYEPACS_IMG_DIR = "data/raw/eyepacs/train"

OUTPUT_CSV = "data/combined_labels.csv"

data = []

# ---------- APTOS ----------
aptos_df = pd.read_csv(APTOS_CSV)

for _, row in aptos_df.iterrows():
    img_name = row["id_code"]
    diagnosis = row["diagnosis"]

    img_path = os.path.join(APTOS_IMG_DIR, img_name + ".png")
    if not os.path.exists(img_path):
        continue

    # label mapping
    if diagnosis == 0:
        label = 0   # Normal
    else:
        label = 1   # Diabetic Retinopathy

    data.append({
        "image": img_name,
        "label": label,
        "source": "aptos"
    })

# ---------- EYEPACS (Glaucoma) ----------
for root, _, files in os.walk(EYEPACS_IMG_DIR):
    for file in files:
        if file.lower().endswith(".jpg"):
            img_name = file.replace(".jpg", "")
            data.append({
                "image": img_name,
                "label": 2,      # Glaucoma (RG)
                "source": "eyepacs"
            })

df = pd.DataFrame(data)
df.to_csv(OUTPUT_CSV, index=False)

print("Combined CSV created:", OUTPUT_CSV)
print(df["label"].value_counts())
