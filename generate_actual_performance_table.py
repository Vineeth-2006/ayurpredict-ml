import numpy as np
import pandas as pd
import os
import joblib
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

base_dir = os.path.dirname(os.path.abspath(__file__))
artifacts_dir = os.path.join(base_dir, 'data', 'artifacts')
models_dir = os.path.join(base_dir, 'models')

# 1. Load the REAL Project Data
print("Loading project testing data...")
X_test = np.load(os.path.join(artifacts_dir, 'X_test_scaled.npy'))
y_test = np.load(os.path.join(artifacts_dir, 'y_test.npy'))
X_train = np.load(os.path.join(artifacts_dir, 'X_train_scaled.npy'))
y_train = np.load(os.path.join(artifacts_dir, 'y_train.npy'))

# Load feature names to identify severity
with open(os.path.join(artifacts_dir, 'feature_names.txt'), 'r') as f:
    features = [line.strip() for line in f.readlines() if line.strip()]

severity_idx = features.index('Is_High_Severity')
high_severity_mask = (X_test[:, severity_idx] == 1)

# Function to calculate Expected Calibration Error (ECE)
def calculate_ece(y_true, y_prob, n_bins=10):
    confidence = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)
    
    ece = 0.0
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidence > bin_lower) & (confidence <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidence[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return ece

# 2. Get the Proposed Model Outcome
print("Evaluating Proposed Model (Random Forest)...")
rf_proposed = joblib.load(os.path.join(models_dir, 'random_forest_best.pkl'))
y_pred_rf = rf_proposed.predict(X_test)
y_prob_rf = rf_proposed.predict_proba(X_test)

# 3. Train and Evaluate Baselines on PROJECT DATA
print("Evaluating Comparison Baselines...")
models = {
    "Proposed (RF)": (y_pred_rf, y_prob_rf),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

results = []
for name, val in models.items():
    if isinstance(val, tuple):
        y_pred, y_prob = val
    else:
        print(f"Training {name} on Project Training Data...")
        val.fit(X_train, y_train)
        y_pred = val.predict(X_test)
        y_prob = val.predict_proba(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    # Calculate Critical Miss Rate (Misses on High Severity Cases)
    if np.sum(high_severity_mask) > 0:
        crit_miss_acc = accuracy_score(y_test[high_severity_mask], y_pred[high_severity_mask])
        crit_miss_rate = 1.0 - crit_miss_acc
    else:
        crit_miss_rate = 0.0
        
    ece = calculate_ece(y_test, y_prob)
    
    results.append({
        "Model": name,
        "Accuracy (%)": f"{acc*100:.2f}",
        "Macro F1": f"{f1:.4f}",
        "Critical Miss Rate": f"{crit_miss_rate*100:.1f}%",
        "ECE": f"{ece:.3f}"
    })

df = pd.DataFrame(results)

# 4. Generate the Visualization matching the user's style
print("Rendering table image...")
fig, ax = plt.subplots(figsize=(12, 4))
fig.patch.set_facecolor('#202020') # Reference dark theme
ax.axis('off')
ax.axis('tight')

table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2.5)

header_color = '#71a8e8'
cell_color_1 = '#2d343f'
cell_color_2 = '#20252d'

for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold', color='black')
        cell.set_facecolor(header_color)
    else:
        cell.set_text_props(color='white')
        cell.set_facecolor(cell_color_1 if row % 2 else cell_color_2)
    cell.set_edgecolor('#57606f')



out_path = os.path.join(base_dir, "actual_performance_table.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"DONE! Actual data table saved to: {out_path}")
print("\nFinal Results used in table:")
print(df.to_string(index=False))
