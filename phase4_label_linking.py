import os
import pandas as pd
from tqdm import tqdm

# ============ PATHS ============
BASE_DIR = "/Users/lekshmikrishna/dep_folder"
LABEL_FILE = os.path.join(BASE_DIR, "documents", "DAIC-WOZ-Labels-FIXED.csv")
AUDIO_DIR = os.path.join(BASE_DIR, "processed_audio", "merged_segments")
OUTPUT_CSV = os.path.join(BASE_DIR, "documents", "final_labels.csv")

print("🎯 Phase 4: Label Linking & Preprocessing Started...")

# ============ LOAD LABELS ============
labels_df = pd.read_csv(LABEL_FILE)
labels_df.columns = labels_df.columns.str.lower()  # normalize column names
print(f"✅ Loaded {len(labels_df)} participants from {LABEL_FILE}")

# ============ GATHER AUDIO FILES ============
audio_files = [f for f in os.listdir(AUDIO_DIR) if f.endswith(".wav")]
print(f"🎧 Found {len(audio_files)} merged audio clips.")

records = []

# ============ MATCH AUDIO FILES TO LABELS ============
for audio_file in tqdm(audio_files, desc="Linking audio with labels"):
    try:
        # Extract participant ID (e.g., "302" from "302_5.wav")
        participant_id = int(audio_file.split("_")[0])

        # Match label row
        label_row = labels_df[labels_df["participant_id"] == participant_id]

        if not label_row.empty:
            phq_score = float(label_row["phq8_score"].values[0])
            binary_label = int(label_row["phq8_binary"].values[0]) if not pd.isna(label_row["phq8_binary"].values[0]) else None

            if binary_label is not None:
                records.append({
                    "file_path": os.path.join(AUDIO_DIR, audio_file),
                    "participant_id": participant_id,
                    "phq_score": phq_score,
                    "label_binary": binary_label,
                    "label_text": "Depressed" if binary_label == 1 else "Not Depressed"
                })
    except Exception as e:
        print(f"⚠️ Error in {audio_file}: {e}")

# ============ SAVE FINAL DATASET ============
final_df = pd.DataFrame(records)
final_df.to_csv(OUTPUT_CSV, index=False)

print("\n✅ Phase 4 Completed Successfully!")
print(f"🧠 Linked {len(final_df)} audio clips with PHQ-8 labels.")
print(f"💾 Saved final dataset at: {OUTPUT_CSV}")
print("\n🔹 Sample data:")
print(final_df.head())
