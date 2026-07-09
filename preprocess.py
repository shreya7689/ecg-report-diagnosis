import wfdb
import pandas as pd
import matplotlib.pyplot as plt
import os
import ast

BASE_PATH = "/Users/shreya/Heart_Disease/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"

# Load metadata
df = pd.read_csv(os.path.join(BASE_PATH, "ptbxl_database.csv"))

# LOAD SCP MAPPING 
scp_df = pd.read_csv(os.path.join(BASE_PATH, "scp_statements.csv"))

# Keep only diagnostic labels
scp_df = scp_df[scp_df["diagnostic"] == 1]

# Map SCP → superclass
scp_mapping = scp_df.set_index("Unnamed: 0")["diagnostic_class"].to_dict()

# Label mapping
CLASS_MAP = {
    "NORM": 0,
    "MI": 1,
    "STTC": 2,
    "HYP": 3,
    "CD": 4
}

os.makedirs("data/ecg_images", exist_ok=True)

def get_label(scp_codes):
    scp_dict = ast.literal_eval(scp_codes)

    labels = []

    for code in scp_dict.keys():
        if code in scp_mapping:
            labels.append(scp_mapping[code])

    # remove duplicates
    labels = list(set(labels))

    # Priority order
    priority = ["MI", "STTC", "HYP", "CD", "NORM"]

    for p in priority:
        if p in labels:
            return CLASS_MAP[p]

    return None


texts = [
    "ECG waveform variations observed across leads",
    "Irregular waveform patterns detected",
    "Abnormal electrical activity observed",
    "Variation in signal morphology across leads"
]

rows = []

for i, row in df.iterrows():
    try:
        record_path = os.path.join(BASE_PATH, row["filename_lr"])
        signal, _ = wfdb.rdsamp(record_path)

        plt.figure(figsize=(6,3))
        plt.plot(signal[:,0])
        plt.axis("off")

        img_name = f"{i}.png"
        plt.savefig(f"data/ecg_images/{img_name}", bbox_inches='tight', pad_inches=0)
        plt.close()

        label = get_label(row["scp_codes"])
        if label is None:
            continue

        text = texts[i % len(texts)]

        rows.append({
            "ecg_image": img_name,
            "text_report": text,
            "label": label,
            "patient_id": row["patient_id"]
        })

    except Exception as e:
        print(e)

df_final = pd.DataFrame(rows)

print("\n FINAL LABEL DISTRIBUTION:")
print(df_final["label"].value_counts())

df_final.to_csv("data/reports.csv", index=False)