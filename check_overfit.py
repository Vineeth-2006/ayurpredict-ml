import numpy as np
import joblib
from sklearn.metrics import accuracy_score, f1_score
import os

base_dir = os.path.dirname(os.path.abspath(__file__))

# Paths
x_train_path = os.path.join(base_dir, 'data', 'artifacts', 'X_train_scaled.npy')
y_train_path = os.path.join(base_dir, 'data', 'artifacts', 'y_train.npy')
x_test_path = os.path.join(base_dir, 'data', 'artifacts', 'X_test_scaled.npy')
y_test_path = os.path.join(base_dir, 'data', 'artifacts', 'y_test.npy')
model_path = os.path.join(base_dir, 'models', 'random_forest_best.pkl')

# Load Data and Model
X_train = np.load(x_train_path)
y_train = np.load(y_train_path)
X_test = np.load(x_test_path)
y_test = np.load(y_test_path)
model = joblib.load(model_path)

# Predict
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate Metrics
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
train_f1 = f1_score(y_train, y_train_pred, average='macro', zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)

print("-" * 40)
print("     OVERFITTING ANALYSIS REPORT")
print("-" * 40)
print(f"Training Set Accuracy: {train_acc * 100:.2f}%")
print(f"Testing Set Accuracy:  {test_acc * 100:.2f}%")
print(f"Accuracy Difference:   {(train_acc - test_acc) * 100:.2f}%")
print("-" * 40)
print(f"Training Set F1 Map:   {train_f1:.4f}")
print(f"Testing Set F1 Map:    {test_f1:.4f}")
print(f"F1 Score Difference:   {(train_f1 - test_f1):.4f}")
print("-" * 40)

if (train_acc - test_acc) > 0.05:
    print("Conclusion: The model shows signs of OVERFITTING. The training accuracy is significantly higher than the testing accuracy.")
elif (train_acc - test_acc) < -0.05:
    print("Conclusion: The model shows signs of UNDERFITTING (or anomalous test behavior).")
else:
    print("Conclusion: The model generalizes well. There is NO significant overfitting.")
print("-" * 40)
