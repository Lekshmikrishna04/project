import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler
import os

print("📊 Phase 5: Splitting & Balancing Dataset")

# Paths
base_dir = "/Users/lekshmikrishna/dep_folder"
input_file = os.path.join(base_dir, "documents", "final_labels.csv")
output_dir = os.path.join(base_dir, "documents")
os.makedirs(output_dir, exist_ok=True)

# Load dataset
df = pd.read_csv(input_file)
print(f"✅ Loaded {len(df)} samples from final_labels.csv")

# Label distribution before split
print("\nLabel distribution before split:")
print(df['label_text'].value_counts())

# Encode labels numerically
df['label_binary'] = df['label_text'].map({'Not Depressed': 0, 'Depressed': 1})

# Split dataset
train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df['label_binary'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label_binary'], random_state=42)

# Save splits
train_df.to_csv(os.path.join(output_dir, "train_split.csv"), index=False)
val_df.to_csv(os.path.join(output_dir, "val_split.csv"), index=False)
test_df.to_csv(os.path.join(output_dir, "test_split.csv"), index=False)

print(f"\n✅ Split completed successfully!")
print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# Show distribution
print("\nLabel distribution in Train/Val/Test:")
print("Train:\n", train_df['label_text'].value_counts())
print("Val:\n", val_df['label_text'].value_counts())
print("Test:\n", test_df['label_text'].value_counts())

# 🔹 Balance training data using Random OverSampling
ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(train_df[['file_path']], train_df['label_binary'])

train_balanced = pd.concat([X_resampled, y_resampled], axis=1)
train_balanced = train_balanced.merge(df[['file_path', 'label_text']], on='file_path', how='left').drop_duplicates('file_path')

train_balanced.to_csv(os.path.join(output_dir, "train_balanced.csv"), index=False)
print(f"\n⚖️  Balanced training set saved: {len(train_balanced)} samples")
print(train_balanced['label_text'].value_counts())
