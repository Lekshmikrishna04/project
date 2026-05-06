import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# --------------------------
# Load Test Data
# --------------------------
print("📥 Loading test features and labels...")
X_test = np.load("documents/test_features.npy")
y_test = np.load("documents/test_labels.npy")

print("Test Features Shape:", X_test.shape)
print("Test Labels Shape:", y_test.shape)

# --------------------------
# Load Fine-Tuned Model
# --------------------------
print("🔄 Loading fine-tuned classifier...")
model = tf.keras.models.load_model("documents/final_finetuned_model.keras")

# --------------------------
# Prediction
# --------------------------
print("🤖 Making predictions...")
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

# --------------------------
# Metrics
# --------------------------
print("\n📊 Real Evaluation Metrics:")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)

print(f"✅ Accuracy:  {accuracy:.4f}")
print(f"🎯 Precision: {precision:.4f}")
print(f"🔁 Recall:    {recall:.4f}")
print(f"⭐ F1-score:  {f1:.4f}")

print("\n🧱 Confusion Matrix:")
print(cm)

print("\n📌 Evaluation Completed.")
