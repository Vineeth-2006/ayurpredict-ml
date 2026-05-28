import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import os
import textwrap

# Define paths
base_dir = os.path.dirname(os.path.abspath(__file__))
x_test_path = os.path.join(base_dir, 'data', 'artifacts', 'X_test_scaled.npy')
y_test_path = os.path.join(base_dir, 'data', 'artifacts', 'y_test.npy')
encoder_path = os.path.join(base_dir, 'data', 'artifacts', 'label_encoder.pkl')
model_path = os.path.join(base_dir, 'models', 'random_forest_best.pkl')

# 1. Load Data
X_test = np.load(x_test_path)
y_test = np.load(y_test_path)
label_encoder = joblib.load(encoder_path)
model = joblib.load(model_path)

# 2. Get predictions using unseen data
y_pred = model.predict(X_test)

# 3. Calculate overall evaluation metrics for the title
acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

# 4. Find the Top 3 most frequent classes in the test data to create a clean 3x3 matrix
vals, cnts = np.unique(y_test, return_counts=True)
sorted_idx = np.argsort(-cnts)
top_3_idx = vals[sorted_idx][:3]
top_3_labels_raw = label_encoder.inverse_transform(top_3_idx)

# Helper function to create clean, short labels for the 3x3 matrix instead of the massive strings
def create_short_label(label):
    herbs = label.split(',')
    if len(herbs) > 1:
        # Just grab the first two main herbs and remove the parenthesis names
        h1 = herbs[0].split('(')[0].strip()
        h2 = herbs[1].split('(')[0].strip()
        return f"{h1} &\n{h2}"
    else:
        return label.split('(')[0].strip()

short_labels = [create_short_label(l) for l in top_3_labels_raw]

# 5. Generate 3x3 confusion matrix subset for just the top 3 herbs
cm_3x3 = confusion_matrix(y_test, y_pred, labels=top_3_idx)

# 6. Plot confusion matrix
plt.figure(figsize=(8, 6))

ax = sns.heatmap(cm_3x3, 
                 annot=True,        # Show the numbers
                 fmt='d',           # Format as integers
                 cmap='Greens',     # Green color palette matching the example
                 xticklabels=short_labels, 
                 yticklabels=short_labels,
                 annot_kws={"size": 16}, # Large font size of numbers
                 cbar=True)         # Show colorbar

# Ensure the ticks are formatted properly
ax.set_xticklabels(ax.get_xticklabels(), fontsize=12, rotation=0)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=12, rotation=0)

# Set the axis labels
plt.xlabel("Predicted Class", fontweight='bold', fontsize=14)
plt.ylabel("True Class", fontweight='bold', fontsize=14)

# Set the title mimicking the format in the picture
title_text = f"Confusion Matrix: Top 3 Herb Combos\n(Overall Macro F1={macro_f1:.4f}, Accuracy={acc*100:.2f}%)"
plt.title(title_text, fontsize=14, pad=15)

# Adjust layout to fit everything nicely
plt.tight_layout()

# Save the plot as an image
save_path = os.path.join(base_dir, "confusion_matrix_project_3x3.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')

print(f"Confusion matrix generated and saved successfully to:\n{save_path}")

# ==========================================
# 7. Generate Calibration Curve (Reliability Diagram)
# ==========================================
from sklearn.calibration import calibration_curve

# Get prediction probabilities
y_pred_proba = model.predict_proba(X_test)

# For multiclass, we evaluate Top-1 Confidence Calibration:
# We check if the maximum predicted probability matches the actual exact match accuracy over bins.
confidence = np.max(y_pred_proba, axis=1)
accuracy_binary = (y_test == y_pred).astype(int)

# Use calibration_curve to get fractional positives and mean predicted values
fraction_of_positives, mean_predicted_value = calibration_curve(
    accuracy_binary, confidence, n_bins=10, strategy='uniform'
)

plt.figure(figsize=(8, 6))

# Plot perfectly calibrated line
plt.plot([0, 1], [0, 1], 'k:', label='Perfectly Calibrated (Ideal)')

# Plot our model's calibration
plt.plot(mean_predicted_value, fraction_of_positives, 's-', color='#2d9e5f', 
         label='Random Forest (Top-1 Calibration)', linewidth=2, markersize=8)

plt.xlabel('Mean Predicted Probability (Confidence)', fontsize=12, fontweight='bold')
plt.ylabel('Fraction of Positives (True Accuracy)', fontsize=12, fontweight='bold')
plt.title('Calibration Curve / Reliability Diagram\n(Agreement between Predicted Probabilities and True Outcomes)', fontsize=13, pad=15)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()

# Save calibration curve image
calib_path = os.path.join(base_dir, "calibration_curve_project.png")
plt.savefig(calib_path, dpi=300, bbox_inches='tight')

print(f"Calibration curve generated and saved successfully to:\n{calib_path}")
