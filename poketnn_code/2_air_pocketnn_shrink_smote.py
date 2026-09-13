import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.utils.prune as prune
import numpy as np
import datetime
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from imblearn.over_sampling import SMOTE
from collections import Counter

from utils2 import *
from logger_utils import *

# =========================
# QUANTIZZAZIONE SEMPLICE
# =========================
def quantize_tensor(x, num_bits=8):
    qmin = -2**(num_bits-1)
    qmax = 2**(num_bits-1) - 1
    scale = x.abs().max() / qmax + 1e-8
    x_q = torch.clamp((x / scale).round(), qmin, qmax)
    return x_q * scale


# =========================
# MODELLO POCKETNN
# =========================
class PocketNN(nn.Module):
    def __init__(self, num_features, h1, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(num_features, h1, bias=True)
        self.fc2 = nn.Linear(h1, num_classes, bias=True)

    def forward(self, x):
        x = quantize_tensor(x, 8)
        x = torch.relu(quantize_tensor(self.fc1(x), 8))
        x = quantize_tensor(self.fc2(x), 8)
        return x


# =========================
# STIMA MEMORIA
# =========================
def estimate_memory(model, bits=8):
    total_params = sum(p.numel() for p in model.parameters())
    total_bytes = total_params * bits / 8
    print(f"Parametri totali: {total_params}")
    print(f"Memoria stimata: {total_bytes:.2f} bytes")


# =========================
# CONFIG
# =========================
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M") + "_PocketNN_shrink"
log_file = start_logging(prefix=f"PocketNN_shrink{session_id}")
log_folder = "../logs/pocketnn_experiment"
os.makedirs(log_folder, exist_ok=True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# DATASET
# =========================
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')
num_features = x_train_np.shape[-1]

print(f"Distribuzione originale Train: {Counter(y_train_np)}")

# SMOTE
smote = SMOTE(random_state=42)
x_train_resampled, y_train_resampled = smote.fit_resample(x_train_np, y_train_np)

print(f"Distribuzione dopo SMOTE: {Counter(y_train_resampled)}")

# Tensor
x_train = torch.tensor(x_train_resampled, dtype=torch.float32)
y_train = torch.tensor(y_train_resampled, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=1024, shuffle=False)


# =========================
# MODELLO BASE (15 → 8 → 5)
# =========================
h1 = 8
model = PocketNN(num_features, h1, num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)

print("\n--- Training PocketNN ---")
for epoch in range(300):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()


# =========================
# PRUNING
# =========================
print("\n--- Pruning 40% ---")
prune.ln_structured(model.fc1, name="weight", amount=0.4, n=2, dim=0)

# calcolo nuova dimensione
h1_new = model.fc1.weight.shape[0] - int(model.fc1.weight.shape[0] * 0.4)

print(f"Nuova dimensione hidden: {h1_new}")

# =========================
# MODELLO RIDOTTO
# =========================
model_small = PocketNN(num_features, h1_new, num_classes).to(device)

optimizer_small = optim.AdamW(model_small.parameters(), lr=0.0005)

history = {'train_loss': [], 'test_acc': []}

print("\n--- Fine-tuning modello ridotto ---")
for epoch in range(150):
    model_small.train()
    running_loss = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer_small.zero_grad()
        loss = criterion(model_small(inputs), targets)
        loss.backward()
        optimizer_small.step()
        running_loss += loss.item()

    # evaluation
    model_small.eval()
    correct = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            preds = torch.max(model_small(inputs), 1)[1]
            correct += (preds == targets).sum().item()

    acc = 100 * correct / len(x_test_np)
    history['train_loss'].append(running_loss / len(train_loader))
    history['test_acc'].append(acc)

    print(f"Epoch {epoch}: Accuracy {acc:.2f}%")


# =========================
# REPORT FINALE
# =========================
print("\n" + "="*50)
print("REPORT MEMORIA POCKETNN:")
estimate_memory(model_small, bits=8)
print("="*50)

# =========================
# VALUTAZIONE
# =========================
class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3','Class_4','Class_5']
evaluate_model(model_small, test_loader, device, class_names)

#===================================================
# GENERAZIONE & SALVATAGGIO DEI GRAFICI AGGIORNATI
# ===================================================

# 1. Grafico Learning Curve (Loss + Test Accuracy)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

ax1.plot(history['train_loss'], color='#d62728', linewidth=2, label='Training Loss')
ax1.set_title(f'PocketNN Integer-Only Inference with Structured Shrinking & SMOTE ({num_features} -> {h1_new} -> {num_classes})',
    fontsize=12,
    fontweight="bold",
)
ax1.set_ylabel('Loss', fontsize=11)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right')

ax2.plot(history['test_acc'], color='#1f77b4', linewidth=2, label='Test Accuracy (%)')
ax2.set_xlabel('Epoche di Fine-tuning', fontsize=11)
ax2.set_ylabel('Accuratezza (%)', fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='lower right')

plt.tight_layout()
curve_path = os.path.join(log_folder, f"learning_curve_pocketnn_{session_id}.png")
plt.savefig(curve_path, dpi=300)
plt.close()
print(f"\n[INFO] Grafico Learning Curve salvato in: {curve_path}")

# 2. Grafico Matrice di Confusione
model_small.eval()
all_preds = []
all_targets = []
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.to(device)
        outputs = model_small(inputs)
        preds = torch.max(outputs, 1)[1]
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(targets.numpy())

cm = confusion_matrix(all_targets, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, cbar=True)
plt.title(
    "Confusion Matrix - PocketNN Integer-Only Inference (Test Set)",
    fontsize=13,
    fontweight="bold",
    pad=15,
)

plt.xlabel('Predicted Labels', fontsize=11)
plt.ylabel('True Labels', fontsize=11)
plt.tight_layout()

cm_path = os.path.join(log_folder, f"confusion_matrix_pocketnn_{session_id}.png")
plt.savefig(cm_path, dpi=300)
plt.close()
print(f"[INFO] Matrice di Confusione salvata in: {cm_path}")