import torch
import numpy as np
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from tensorflow.keras.models import load_model

# === CONFIG ===
MODEL_PATH = "documents/final_finetuned_model.keras"
THRESHOLD = 0.55  # above = depressed, below = not depressed

print("🔄 Loading Wav2Vec2 and fine-tuned classifier...")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
classifier = load_model(MODEL_PATH)
print("✅ Models loaded successfully!\n")

# === Load and preprocess audio ===
audio_path = input("Enter path to the audio file (.wav): ").strip()
print(f"🎧 Processing: {audio_path}")
audio, sr = librosa.load(audio_path, sr=16000)
audio, _ = librosa.effects.trim(audio, top_db=25)
audio = librosa.util.normalize(audio)

# === Extract Wav2Vec2 features ===
inputs = processor(audio, sampling_rate=sr, return_tensors="pt", padding=True)
with torch.no_grad():
    embeddings = wav2vec_model(**inputs).last_hidden_state.mean(dim=1).squeeze().numpy()

# === Model Prediction ===
score = classifier.predict(np.expand_dims(embeddings, axis=0))[0][0]

# === Decision ===
if score >= THRESHOLD:
    result = "🧠 The person in the audio is DEPRESSED."
else:
    result = "😃 The person in the audio is NOT DEPRESSED."

print("\n🧩 Final Prediction Result:")
print(result)
print(f"Prediction Score: {score:.3f}")
print("\n✅ Real Audio Testing Completed Successfully!")