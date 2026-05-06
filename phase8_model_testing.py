import tensorflow as tf
import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
import os

# ----------------------------
# CONFIG
# ----------------------------
MODEL_PATH = "/Users/lekshmikrishna/dep_folder/documents/best_model_v6.h5"
WAV2VEC_MODEL = "facebook/wav2vec2-base-960h"
THRESHOLD = 0.43

print("🚀 Phase 8: Model Testing Started...")

# ----------------------------
# LOAD TRAINED MODEL
# ----------------------------
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    raise SystemExit(f"❌ Error loading model: {e}")

# ----------------------------
# LOAD WAV2VEC2 FEATURE EXTRACTOR
# ----------------------------
print(f"🎧 Loading Wav2Vec2 feature extractor: {WAV2VEC_MODEL}")
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC_MODEL)
wav2vec_model = Wav2Vec2Model.from_pretrained(WAV2VEC_MODEL)

# ----------------------------
# GET AUDIO FILE INPUT
# ----------------------------
audio_path = input("🎤 Enter path to audio file (.wav): ").strip()

if not os.path.exists(audio_path):
    raise FileNotFoundError(f"Audio file not found at: {audio_path}")

# ----------------------------
# LOAD AUDIO
# ----------------------------
waveform, sample_rate = torchaudio.load(audio_path)
if sample_rate != 16000:
    resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
    waveform = resampler(waveform)
input_values = feature_extractor(
    waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt"
).input_values

# ----------------------------
# EXTRACT FEATURES
# ----------------------------
with torch.no_grad():  # <-- Correct (PyTorch version)
    outputs = wav2vec_model(input_values)
    features = outputs.last_hidden_state.mean(dim=1).numpy()

# ----------------------------
# MAKE PREDICTION
# ----------------------------
prob = model.predict(features)[0][0]
label = 1 if prob >= THRESHOLD else 0

# ----------------------------
# DISPLAY RESULT
# ----------------------------
print("\n🔍 Prediction Summary:")
print(f"Predicted Probability: {prob:.4f}")
print(f"Applied Threshold: {THRESHOLD}")
if label == 1:
    print("🧠 Model Output: Depressed 😔")
else:
    print("🙂 Model Output: Non-Depressed 😊")
