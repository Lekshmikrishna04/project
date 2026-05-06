import os
import pandas as pd

# === PATH CONFIGURATION ===
BASE_DIR = os.getcwd()
AUDIO_DIR = os.path.join(BASE_DIR, "DAIC_WOZ_AUDIO_ONLY")
DOC_DIR = os.path.join(BASE_DIR, "documents")

print("📂 Base directory:", BASE_DIR)
print("🎧 Audio folder:", AUDIO_DIR)
print("🧾 Documents folder:", DOC_DIR)

# === STEP 1: Check if main folders exist ===
if not os.path.exists(AUDIO_DIR):
    print("❌ ERROR: DAIC_WOZ_AUDIO_ONLY folder not found.")
else:
    print("✅ Audio folder found with", len(os.listdir(AUDIO_DIR)), "participants.")

if not os.path.exists(DOC_DIR):
    print("❌ ERROR: 'documents' folder not found.")
else:
    print("✅ Documents folder found with files:", os.listdir(DOC_DIR))

# === STEP 2: List one sample participant ===
participants = sorted([p for p in os.listdir(AUDIO_DIR) if p.endswith("_P")])
if participants:
    print("\n👀 Sample participant folder:", participants[0])
    sample_path = os.path.join(AUDIO_DIR, participants[0])
    print("📁 Contents:", os.listdir(sample_path))
else:
    print("⚠️ No participant folders found in audio directory.")

# === STEP 3: Check label CSVs (if exist) ===
label_files = [f for f in os.listdir(DOC_DIR) if f.endswith(".csv")]
if label_files:
    print("\n🧩 CSV files in documents:")
    for csv_file in label_files:
        print(" -", csv_file)
else:
    print("⚠️ No CSV files found in 'documents' folder yet.")
