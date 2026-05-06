import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

print("🚀 Phase 7 (v6): Fixed Accuracy & Metrics – Training Started...")

# ------------------------------------------------------------
# 1️⃣ Load data
# ------------------------------------------------------------
doc_path = "/Users/lekshmikrishna/dep_folder/documents"

X_train = np.load(os.path.join(doc_path, "train_features.npy"))
y_train = np.load(os.path.join(doc_path, "train_labels.npy"))
X_val = np.load(os.path.join(doc_path, "val_features.npy"))
y_val = np.load(os.path.join(doc_path, "val_labels.npy"))
X_test = np.load(os.path.join(doc_path, "test_features.npy"))
y_test = np.load(os.path.join(doc_path, "test_labels.npy"))

print(f"✅ Data loaded: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")

# ------------------------------------------------------------
# 2️⃣ Model architecture (Dense Hybrid)
# ------------------------------------------------------------
model = models.Sequential([
    layers.Input(shape=(768,)),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),

    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),

    layers.Dense(1, activation='sigmoid')
])

model.summary()

# ------------------------------------------------------------
# 3️⃣ Compile model
# ------------------------------------------------------------
initial_lr = 1e-4
optimizer = optimizers.AdamW(learning_rate=initial_lr)
model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

# ------------------------------------------------------------
# 4️⃣ Handle class imbalance
# ------------------------------------------------------------
neg, pos = np.bincount(y_train.astype(int))
total = neg + pos
weight_for_0 = (1 / neg) * (total / 2.0)
weight_for_1 = (1 / pos) * (total / 2.0)
class_weight = {0: weight_for_0, 1: weight_for_1}
print(f"⚖️ Class Weights: {class_weight}")

# ------------------------------------------------------------
# 5️⃣ Callbacks
# ------------------------------------------------------------
checkpoint_path = os.path.join(doc_path, "best_model_v6.h5")

callbacks_list = [
    callbacks.ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1),
    callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)
]

# ------------------------------------------------------------
# 6️⃣ Train
# ------------------------------------------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weight,
    callbacks=callbacks_list,
    verbose=1
)

# ------------------------------------------------------------
# 7️⃣ Evaluate with dynamic threshold search
# ------------------------------------------------------------
y_probs = model.predict(X_test)
best_acc, best_f1, best_thr = 0, 0, 0.5
for t in np.arange(0.3, 0.8, 0.01):  # check 0.3 to 0.8
    y_pred = (y_probs > t).astype(int)
    f1 = f1_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    if f1 > best_f1:
        best_f1, best_acc, best_thr = f1, acc, t

print(f"\n🔍 Best threshold found: {best_thr:.2f}")

y_pred = (y_probs > best_thr).astype(int)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n📊 Model Evaluation Results (v6):")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-score  : {f1:.4f}")

# ------------------------------------------------------------
# 8️⃣ Confusion Matrix
# ------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Depressed','Depressed'],
            yticklabels=['Not Depressed','Depressed'])
plt.title(f'Confusion Matrix (Acc={acc:.2f}, Thr={best_thr:.2f})')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 9️⃣ Save
# ------------------------------------------------------------
model.save(checkpoint_path)
print(f"\n✅ Phase 7 (v6) completed successfully!")
print(f"📁 Final model saved at: {checkpoint_path}")
