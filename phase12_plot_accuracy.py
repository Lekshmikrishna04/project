# phase12_plot_accuracy.py
import matplotlib.pyplot as plt
import numpy as np

# =============================
# YOUR MODEL PERFORMANCE VALUES
# =============================
test_accuracy = 0.8783  # 87.83% (your Phase-9 test accuracy)
baseline_accuracy = 0.50  # Example baseline (random prediction)

# Bar chart labels and values
labels = ["Baseline", "Fine-Tuned Model"]
values = [baseline_accuracy, test_accuracy]

# =============================
# PLOT (IEEE STYLE)
# =============================
plt.figure(figsize=(6, 5))
bars = plt.bar(labels, values)

# Add percentage labels above bars
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        yval + 0.02,
        f"{yval*100:.2f}%",
        ha='center',
        fontsize=12
    )

# Title and labels
plt.ylabel("Accuracy", fontsize=12)
plt.title("Model Accuracy Comparison", fontsize=14)

# Remove top and right border (IEEE style)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

# Save & show
plt.tight_layout()
plt.savefig("accuracy_plot.png", dpi=300)
plt.show()

print("📊 Accuracy plot saved as: accuracy_plot.png")
