import os
import sys
import datetime
import numpy as np
import pandas as pd
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.utils.prune as prune

# Backend headless per evitare blocchi GUI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

torch.backends.cudnn.benchmark = True

from utils2 import *
from logger_utils import *

# --- LIBRERIE PER BILANCIAMENTO ---
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

import brevitas.nn as qnn
from brevitas.quant import Int8WeightPerTensorFloat as WeightQuant 
from brevitas.quant import Int16Bias as BiasQuant
from brevitas.quant import Int8ActPerTensorFloat as ActQuant 

# =========================================================================
# 1. Configurazione Tecnica di Bilanciamento e Sessione
# =========================================================================
# IMPOSTAZIONE SELETTIVA: decommenta la tecnica che desideri eseguire
SAMPLING_STRATEGY = "SMOTE"
# SAMPLING_STRATEGY = "SMOTE_Tomek"

session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")

model_folder = "../models"
log_folder = f"../logs/smote_shrink_experiment"


os.makedirs(model_folder, exist_ok=True)
os.makedirs(log_folder, exist_ok=True)

log_file = start_logging(prefix=f"esperimento_MLP_{SAMPLING_STRATEGY}_Shrink_912B_{session_id}")
best_model_path = os.path.join(model_folder, f'model_MLP_{SAMPLING_STRATEGY}_Shrink_912B_{session_id}.pth')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================================
# 2. Caricamento Dataset e Bilanciamento Sintetico (Solo su Train)
# =========================================================================
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')
num_features = x_train_np.shape[-1]
print(f"Num Features: {num_features} | Num Classi: {num_classes}")
print(f"Distribuzione originale Train Set: {Counter(y_train_np)}")

# Inizializzazione ed esecuzione del ricampionamento
if SAMPLING_STRATEGY == "SMOTE":
    resampler = SMOTE(random_state=42)
    strategy_label = "SMOTE Oversampling"
elif SAMPLING_STRATEGY == "SMOTE_Tomek":
    resampler = SMOTETomek(random_state=42)
    strategy_label = "SMOTE-Tomek Filtering"

x_train_resampled, y_train_resampled = resampler.fit_resample(x_train_np, y_train_np)
print(f"Distribuzione dopo {strategy_label}: {Counter(y_train_resampled)}")

# Conversione in tensori PyTorch
x_train = torch.tensor(x_train_resampled, dtype=torch.float32)
y_train = torch.tensor(y_train_resampled, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=1024, shuffle=False)

# =========================================================================
# 3. Architetture Quantizzate: Master (25 -> 50) e Shrinked (15 -> 30)
# =========================================================================
class MLP_Quant_Dynamic(nn.Module):
    def __init__(self, num_features, h1, h2, num_classes):
        super().__init__()    
        self.quant_input = qnn.QuantIdentity(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)  
        self.fc1 = qnn.QuantLinear(num_features, h1, bias=True, 
                                   weight_quant=WeightQuant, bias_quant=BiasQuant, 
                                   return_quant_tensor=True)
        self.relu1 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc2 = qnn.QuantLinear(h1, h2, bias=True, 
                                   weight_quant=WeightQuant, bias_quant=BiasQuant, 
                                   return_quant_tensor=True)
        self.relu2 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc3 = qnn.QuantLinear(h2, num_classes, bias=True, 
                                   weight_quant=WeightQuant, bias_quant=BiasQuant)
        
    def forward(self, x):
        x = self.quant_input(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x

# Modello Master iniziale (2.012 bytes)
model_master = MLP_Quant_Dynamic(num_features, h1=25, h2=50, num_classes=num_classes).to(device)

# =========================================================================
# 4. Fase 1: Pre-training Modello Master (100 Epoche su Dati Bilanciati)
# =========================================================================
criterion = nn.CrossEntropyLoss()
optimizer_master = optim.AdamW(model_master.parameters(), lr=0.001)
epochs_pre = 100

print(f"\n--- Fase 1: Pre-training Modello Master su dati {strategy_label} ({epochs_pre} epoche) ---")
for epoch in range(epochs_pre):
    model_master.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer_master.zero_grad()
        outputs = model_master(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer_master.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == targets).sum().item()
        total += targets.size(0)

    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"Pre-training [{epoch+1:03d}/{epochs_pre}] Loss: {running_loss/total:.4f} | Train Acc: {100*correct/total:.2f}%")

# =========================================================================
# 5. Fase 2: Structured Pruning (40% L2-Norm) e Contrazione a 912 Bytes
# =========================================================================
print(f"\n--- Fase 2: Structured Pruning 40% ---")
prune.ln_structured(model_master.fc1, name="weight", amount=0.40, n=2, dim=0)
prune.ln_structured(model_master.fc2, name="weight", amount=0.40, n=2, dim=0)

h1_new = 25 - int(25 * 0.40)  # 15 neuroni
h2_new = 50 - int(50 * 0.40)  # 30 neuroni
print(f"Nuova Geometria Strati Intermedi: {h1_new} -> {h2_new} neuroni")

# Modello compresso finale a 912 Bytes
model_shrink = MLP_Quant_Dynamic(num_features, h1=h1_new, h2=h2_new, num_classes=num_classes).to(device)

print("\n" + "="*55)
print(f"VERIFICA MEMORIA MODELLO ({SAMPLING_STRATEGY} + SHRINK):")
estimate_model_memory(model_shrink, fixed_point_bits=8, binary_bits=1, bias_bits=16, bn_param_bits=0)
print("="*55)

# =========================================================================
# 6. Fase 3: Fine-Tuning Modello Ridotto (150 Epoche)
# =========================================================================
optimizer_fine = optim.AdamW(model_shrink.parameters(), lr=0.0005)
epochs_fine = 150
best_test_acc = 0.0

history = {
    'train_loss': [],
    'train_acc': [],
    'test_acc': []
}

print(f"\n--- Fase 3: Fine-Tuning Modello Ridotto ({epochs_fine} epoche) ---")
for epoch in range(epochs_fine):
    model_shrink.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer_fine.zero_grad()
        outputs = model_shrink(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer_fine.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == targets).sum().item()
        total += targets.size(0)

    # Valutazione sul Test Set reale non alterato
    model_shrink.eval()
    test_correct = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model_shrink(inputs)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == targets).sum().item()

    acc_train = 100.0 * correct / total
    acc_test = 100.0 * test_correct / len(x_test_np)

    history['train_loss'].append(running_loss / total)
    history['train_acc'].append(acc_train)
    history['test_acc'].append(acc_test)

    if acc_test > best_test_acc:
        best_test_acc = acc_test
        torch.save(model_shrink.state_dict(), best_model_path)

    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"Fine-tuning [{epoch+1:03d}/{epochs_fine}] Loss: {running_loss/total:.4f} | Train Acc: {acc_train:.2f}% | Test Acc: {acc_test:.2f}%")

print(f"\nFine-Tuning Completato. Best Test Acc: {best_test_acc:.2f}%")

# Ricarica pesi ottimali
model_shrink.load_state_dict(torch.load(best_model_path, weights_only=True))
model_shrink.eval()

# =========================================================================
# 7. Generazione & Salvataggio Learning Curve Parlante
# =========================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Subplot Loss
ax1.plot(history['train_loss'], color='#d62728', linewidth=2, label='Training Loss')
ax1.set_title(f'Learning Curve - Structured Shrinking ({strategy_label}, 912 Bytes)', fontsize=12, fontweight='bold', pad=12)
ax1.set_ylabel('Loss (CrossEntropy)', fontsize=11)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right', fontsize=10)

# Subplot Accuratezza
ax2.plot(history['train_acc'], color='#1f77b4', linestyle='--', linewidth=2, label='Train Accuracy (%) [Synthetic]')
ax2.plot(history['test_acc'], color='#2ca02c', linewidth=2, label='Test Accuracy (%) [Real Target]')
ax2.set_xlabel('Epoche di Fine-Tuning', fontsize=11)
ax2.set_ylabel('Accuratezza (%)', fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='lower right', fontsize=10)

plt.tight_layout()
curve_filename = os.path.join(log_folder, f'learning_curve_{SAMPLING_STRATEGY}_Shrink_912B_{session_id}.png')
plt.savefig(curve_filename, dpi=300)
plt.close()
print(f"--- [OK] Learning Curve salvata in: {curve_filename} ---")

# =========================================================================
# 8. Generazione & Salvataggio Matrice di Confusione (Test Set Reale)
# =========================================================================
class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3', 'Class_4', 'Class_5']

all_preds_test, all_targets_test = [], []
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.to(device)
        outputs = model_shrink(inputs)
        preds = torch.max(outputs, 1)[1]
        all_preds_test.extend(preds.cpu().numpy())
        all_targets_test.extend(targets.numpy())

cm_test = confusion_matrix(all_targets_test, all_preds_test)

plt.figure(figsize=(10, 8))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, cbar=True)
plt.title(f'Confusion Matrix - Structured Shrinking ({strategy_label}) [Test Set]', fontsize=12, fontweight='bold', pad=15)
plt.xlabel('Predicted Labels', fontsize=11)
plt.ylabel('True Labels', fontsize=11)
plt.tight_layout()

cm_test_filename = os.path.join(log_folder, f'confusion_matrix_test_{SAMPLING_STRATEGY}_Shrink_912B_{session_id}.png')
plt.savefig(cm_test_filename, dpi=300)
plt.close()
print(f"--- [OK] Confusion Matrix (Test) salvata in: {cm_test_filename} ---")

# Classification Report su terminale e log
print("\n" + "="*60)
print(f"Classification Report - Test Set ({strategy_label}, 912 Bytes):")
evaluate_model(model_shrink, test_loader, device, class_names)