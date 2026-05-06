import os
import pandas as pd

print("📂 Starting Phase 2: Cleaning & Matching Labels with Audio...")

# Base paths
BASE_DIR = "/Users/lekshmikrishna/dep_folder"
AUDIO_DIR = os.path.join(BASE_DIR, "DAIC_WOZ_AUDIO_ONLY")
LABELS_PATH = os.path.join(BASE_DIR, "documents", "DAIC-WOZ-Labels-FIXED.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "documents", "cleaned_labels.csv")

# Load labels
df = pd.read_csv(LABELS_PATH)
print(f"✅ Loaded labels: {len(df)} rows")

# Normalize column names (lowercase for consistency)
df.columns = df.columns.str.lower()

# Extract numeric participant IDs from folders like "300_P"
audio_participants = [
    int(f.split("_")[0]) for f in os.listdir(AUDIO_DIR)
    if os.path.isdir(os.path.join(AUDIO_DIR, f)) and f.endswith("_P")
]
print(f"🧍 Found {len(audio_participants)} participant folders.")

# Keep only matching participants
df = df[df["participant_id"].isin(audio_participants)]
print(f"🧩 Matched {len(df)} participants with audio files.")

# Save cleaned labels
df.to_csv(OUTPUT_PATH, index=False)
print(f"💾 Cleaned labels saved at: {OUTPUT_PATH}")

# Show sample
print("\n🔹 Sample cleaned data:")
print(df.head(10))
