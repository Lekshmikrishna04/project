import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import Wav2Vec2Processor, WavLMModel
from datasets import load_dataset
import torchaudio

# ----------------------------
# PATHS
# ----------------------------
BASE_DIR = "/Users/lekshmikrishna/dep_folder"
AUDIO_DIR = os.path.join(BASE_DIR, "processed_audio", "merged_segments")
DOC_DIR = os.path.join(BASE_DIR, "documents")

TRAIN_CSV = os.path.join(DOC_DIR, "train_balanced.csv")
VAL_CSV = os.path.join(DOC_DIR, "val_split.csv")
TEST_CSV = os.path.join(DOC_DIR, "test_split.csv")

# ----------------------------
# LOAD MODEL AND PROCESSOR
# ----------------------------
print("🔹 Loading WavLM model and processor (this may take a minute)...")

from transformers import Wav2Vec2FeatureExtractor, AutoModel

processor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
model = AutoModel.from_pretrained("microsoft/wavlm-base-plus")

model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print(f"✅ Model loaded on: {device}")

# ----------------------------
# FUNCTION: Extract Features
# ----------------------------
def extract_features(csv_path, save_name):
    df = pd.read_csv(csv_path)
    features, labels = [], []

    print(f"\n🎧 Processing {len(df)} audio files from: {os.path.basename(csv_path)}")

    for i, row in tqdm(df.iterrows(), total=len(df)):
        file_path = row["file_path"]
        label = row["label_binary"]

        if not os.path.exists(file_path):
            continue

        try:
            # Load and resample audio
            speech, sr = torchaudio.load(file_path)
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
                speech = resampler(speech)
            speech = speech.squeeze().numpy()

            # Process audio through WavLM
            input_values = processor(speech, return_tensors="pt", sampling_rate=16000, padding=True).input_values
            input_values = input_values.to(device)

            with torch.no_grad():
                outputs = model(input_values).last_hidden_state
                embedding = torch.mean(outputs, dim=1).squeeze().cpu().numpy()  # 768-dim vector

            features.append(embedding)
            labels.append(label)

        except Exception as e:
            print(f"⚠️ Error processing {file_path}: {e}")

    # Save features
    feature_array = np.array(features)
    np.save(os.path.join(DOC_DIR, f"{save_name}_features.npy"), feature_array)
    np.save(os.path.join(DOC_DIR, f"{save_name}_labels.npy"), np.array(labels))

    print(f"✅ Saved {save_name} features: {feature_array.shape}")
    return feature_array.shape

# ----------------------------
# RUN EXTRACTION
# ----------------------------
extract_features(TRAIN_CSV, "train")
extract_features(VAL_CSV, "val")
extract_features(TEST_CSV, "test")

print("\n🎯 Phase 6 completed successfully!")
print("📁 Extracted features saved in:", DOC_DIR)
