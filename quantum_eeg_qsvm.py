import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# =========================
# LOAD EEG DATASET (LOCAL)
# =========================
data = pd.read_csv("EEG_Eye_State.csv")
print("Loaded EEG Eye State dataset successfully.")

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values   # 0 = eyes open, 1 = eyes closed

# =========================
# PREPROCESSING
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reduce features for quantum circuit (qubit limitation)
pca = PCA(n_components=4)
X_reduced = pca.fit_transform(X_scaled)

# Train–test split
X_train, X_test, y_train, y_test = train_test_split(
    X_reduced, y, test_size=0.2, random_state=42
)

# =========================
# CLASSICAL SVM (FULL DATA)
# =========================
svm = SVC(kernel="rbf")
svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)

# =========================
# SUBSAMPLE FOR QUANTUM SVM
# =========================
# Quantum kernel methods scale as N^2
MAX_Q_SAMPLES = 200

X_train_q = X_train[:MAX_Q_SAMPLES]
y_train_q = y_train[:MAX_Q_SAMPLES]

X_test_q = X_test[:MAX_Q_SAMPLES]
y_test_q = y_test[:MAX_Q_SAMPLES]

# =========================
# QUANTUM SVM (QSVM)
# =========================
feature_map = ZZFeatureMap(feature_dimension=4, reps=2)

quantum_kernel = FidelityQuantumKernel(
    feature_map=feature_map
)

qsvm = SVC(kernel=quantum_kernel.evaluate)
qsvm.fit(X_train_q, y_train_q)

qsvm_pred = qsvm.predict(X_test_q)
qsvm_acc = accuracy_score(y_test_q, qsvm_pred)

# =========================
# RESULTS
# =========================
print("Classical SVM Accuracy:", round(svm_acc, 3))
print("Quantum SVM Accuracy  :", round(qsvm_acc, 3))
print("QSVM trained on", MAX_Q_SAMPLES, "samples")

# =========================
# SUMMARY TABLE (EXTRA)
# =========================
summary = pd.DataFrame({
    "Model": ["Classical SVM", "Quantum SVM"],
    "Training Samples": [len(X_train), len(X_train_q)],
    "Testing Samples": [len(X_test), len(X_test_q)],
    "Accuracy": [svm_acc, qsvm_acc]
})

print("\nModel Comparison Summary:")
print(summary)

# =========================
# VISUALIZATION
# =========================

# ---- PCA Visualization ----
plt.figure(figsize=(6, 5))
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, cmap="coolwarm", s=5)
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("EEG Data Distribution after PCA")
plt.colorbar(label="Eye State (0=open, 1=closed)")
plt.show()

# ---- Accuracy Comparison Bar Chart ----
models = ["Classical SVM", "Quantum SVM"]
accuracies = [svm_acc, qsvm_acc]

plt.figure(figsize=(6, 4))
plt.bar(models, accuracies)
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison: Classical SVM vs Quantum SVM")
plt.ylim(0, 1)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.show()

# ---- Confusion Matrix: Classical SVM ----
cm_classical = confusion_matrix(y_test, svm_pred)
disp1 = ConfusionMatrixDisplay(confusion_matrix=cm_classical)
disp1.plot()
plt.title("Confusion Matrix - Classical SVM")
plt.show()

# ---- Confusion Matrix: Quantum SVM ----
cm_quantum = confusion_matrix(y_test_q, qsvm_pred)
disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_quantum)
disp2.plot()
plt.title("Confusion Matrix - Quantum SVM")
plt.show()

# =========================
# LIMITATIONS (PRINTED)
# =========================
print("\nLimitations:")
print("- QSVM trained on a reduced subset due to N^2 kernel scaling")
print("- Quantum simulation overhead limits scalability")
print("- EEG signals are noisy and only basic preprocessing was used")
