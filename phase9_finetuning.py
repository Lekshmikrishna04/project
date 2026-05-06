"""
PHASE 9: FINE-TUNING Wav2Vec2-based Depression Detection Model
Goal: Improve accuracy from ~70% → 85–90%
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
import matplotlib.pyplot as plt
import os

print("🚀 Phase 9: Fine-Tuning Started...")

# -----------------------------
# ✅ Load pre-extracted Wav2Vec2 features
# -----------------------------
X_train = np.load("documents/train_features.npy")
y_train = np.load("documents/train_labels.npy")
X_val   = np.load("documents/val_features.npy")
y_val   = np.load("documents/val_labels.npy")
X_test  = np.load("documents/test_features.npy")
y_test  = np.load("documents/test_labels.npy")

print(f"✅ Data Loaded Successfully!")
print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# -----------------------------
# ✅ Normalize the features
# -----------------------------
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# -----------------------------
# ✅ Define Fine-Tuned Model (Hybrid Dense Network)
# -----------------------------
def build_finetuned_model(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        layers.Dense(1, activation='sigmoid')  # Binary classification
    ])
    return model

model = build_finetuned_model(X_train.shape[1])
model.summary()

# -----------------------------
# ✅ Compile model
# -----------------------------
optimizer = optimizers.AdamW(learning_rate=1e-4)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# ✅ Define Callbacks
# -----------------------------
callbacks_list = [
    callbacks.ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.ModelCheckpoint(
        filepath="documents/best_finetuned_model.h5",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# -----------------------------
# ✅ Class Weights (handle imbalance)
# -----------------------------
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(y_train)
weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weights = dict(zip(classes, weights))
print(f"⚖️ Class Weights: {class_weights}")

# -----------------------------
# ✅ Train the model
# -----------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=80,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks_list,
    verbose=1
)

# -----------------------------
# ✅ Evaluate on test set
# -----------------------------
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n📊 Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

# -----------------------------
# ✅ Plot training curves
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Fine-Tuning Accuracy')
plt.savefig("documents/fine_tuning_accuracy_curve.png")
plt.show()

# -----------------------------
# ✅ Save Final Model
# -----------------------------
model.save("documents/final_finetuned_model.keras")
print("✅ Fine-Tuned Model saved successfully at: documents/final_finetuned_model.keras")
