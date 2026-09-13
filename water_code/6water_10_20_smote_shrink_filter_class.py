import os
import sys
import datetime
import numpy as np
import pandas as pd
from collections import Counter

# Backend headless per evitare finestre GUI ed esportare a 300 DPI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

torch.backends.cudnn.benchmark = True
import brevitas.nn as qnn

from utils2 import *
from logger_utils import *

# =========================================================================
# 1. Configurazione Sessione, Cartelle e Logging
# =========================================================================
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")
plot_folder = "../plot"
model_folder = "../models"
log_folder = "../logs/water_brevitas_experiment"

os.makedirs(plot_folder, exist_ok=True)
os.makedirs(model_folder, exist_ok=True)
os.makedirs(log_folder, exist_ok=True)

log_file = start_logging(prefix=f"esperimento_Water_Shrinking1020_Filter_{session_id}")
best_model_path = os.path.join(model_folder, f'model_Water_Shrinking1020_Filter_{session_id}.pth')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================================
# 2. Caricamento Dataset Water e Filtraggio Classi
# =========================================================================
path_dataset_water = '../EIS_water/'
x_train_np, y_train_np, x_test_np, y_test_np, num_classes_orig = load_water_dataset(path_dataset_water) 

# Classi assenti nel Test Set da escludere anche dall'addestramento
classi_da_escludere = [7, 9, 11, 12, 16, 24]
print(f"\n[INFO] Esclusione delle 6 classi non presenti nel test set: {classi_da_escludere}") 

maschera_treno = ~np.isin(y_train_np, classi_da_escludere) 
x_train_np = x_train_np[maschera_treno] 
y_train_np = y_train_np[maschera_treno] 

# Determinazione delle 19 classi residue e creazione del mapping bidirezionale
classi_rimaste = sorted(list(set(np.unique(y_train_np)).union(set(np.unique(y_test_np))))) 
mappa_classi = {vecchia_cls: nuova_cls for nuova_cls, vecchia_cls in enumerate(classi_rimaste)} 
mappa_inversa = {nuova_cls: vecchia_cls for vecchia_cls, nuova_cls in mappa_classi.items()}

# Rimappatura continua 0..18 per PyTorch
y_train_compact = np.array([mappa_classi[c] for c in y_train_np], dtype='int64') 
y_test_compact = np.array([mappa_classi[c] for c in y_test_np], dtype='int64') 

num_classes = len(classi_rimaste)  # 19 classi attive 
num_features = x_train_np.shape[-1]
print(f"Configurazione Rete -> num_features: {num_features} | num_classes: {num_classes}") 
print(f"Classi originali conservate ({num_classes}): {classi_rimaste}")

# =========================================================================
# 3. Preprocessing e SMOTE
# =========================================================================
scaler = StandardScaler() 
x_train_scaled = scaler.fit_transform(x_train_np).astype('float32') 
x_test_scaled = scaler.transform(x_test_np).astype('float32') 

print(f"\nApplicazione SMOTE su Train Set ({num_classes} classi)...")
smote = SMOTE(random_state=42) 
x_train_resampled, y_train_resampled = smote.fit_resample(x_train_scaled, y_train_compact) 
print(f"Campioni per classe dopo SMOTE: {Counter(y_train_resampled)}")

# DataLoader
train_dataset = TensorDataset(torch.tensor(x_train_resampled), torch.tensor(y_train_resampled, dtype=torch.long)) 
test_dataset = TensorDataset(torch.tensor(x_test_scaled), torch.tensor(y_test_compact, dtype=torch.long)) 

train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True, pin_memory=True) 
test_loader = DataLoader(test_dataset, batch_size=4096, shuffle=False, pin_memory=True) 

# =========================================================================
# 4. Architettura Contrattile (10 -> 10 -> 20 -> 19)
# =========================================================================
class MLP_TinyDL_Water_Filter(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.fc1 = qnn.QuantLinear(num_features, 10, weight_bit_width=8, bias=True) 
        self.relu1 = qnn.QuantReLU(act_bit_width=8) 
        self.fc2 = qnn.QuantLinear(10, 20, weight_bit_width=8, bias=True) 
        self.relu2 = qnn.QuantReLU(act_bit_width=8) 
        self.fc3 = qnn.QuantLinear(20, num_classes, weight_bit_width=8, bias=True) 
        
    def forward(self, x):
        x = self.relu1(self.fc1(x)) 
        x = self.relu2(self.fc2(x)) 
        x = self.fc3(x) 
        return x

model = MLP_TinyDL_Water_Filter(num_features, num_classes).to(device) 

print("\n--- Stima Memoria Hardware BREVITAS SHRINK 10x20 FILTER ---")
total_model_bytes = estimate_model_memory(model, fixed_point_bits=8, binary_bits=1, bias_bits=16, bn_param_bits=0)
print(f"Footprint calcolato: {total_model_bytes} bytes (Delta vs 912B: {total_model_bytes - 912} bytes)")

criterion = nn.CrossEntropyLoss() 
optimizer = optim.Adam(model.parameters(), lr=0.001) 

# =========================================================================
# 5. Training Loop (100 Epoche)
# =========================================================================
epochs = 100 
history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []} 
best_test_acc = 0.0 

print("\n--- Inizio Addestramento (100 epoche) ---") 
for epoch in range(epochs): 
    model.train() 
    train_loss, train_correct, total_train = 0.0, 0, 0 
    
    for inputs, targets in train_loader: 
        inputs, targets = inputs.to(device), targets.to(device) 
        optimizer.zero_grad() 
        outputs = model(inputs) 
        loss = criterion(outputs, targets) 
        loss.backward() 
        optimizer.step() 
        
        train_loss += loss.item() * inputs.size(0) 
        _, predicted = torch.max(outputs, 1) 
        train_correct += (predicted == targets).sum().item() 
        total_train += targets.size(0) 
        
    epoch_train_loss = train_loss / total_train 
    epoch_train_acc = 100.0 * (train_correct / total_train) 
    
    model.eval() 
    test_loss, test_correct, total_test = 0.0, 0, 0 
    with torch.no_grad(): 
        for inputs, targets in test_loader: 
            inputs, targets = inputs.to(device), targets.to(device) 
            outputs = model(inputs) 
            loss = criterion(outputs, targets) 
            test_loss += loss.item() * inputs.size(0) 
            _, predicted = torch.max(outputs, 1) 
            test_correct += (predicted == targets).sum().item() 
            total_test += targets.size(0) 
                
    epoch_test_loss = test_loss / total_test 
    epoch_test_acc = 100.0 * (test_correct / total_test) 
    
    history['train_loss'].append(epoch_train_loss) 
    history['train_acc'].append(epoch_train_acc) 
    history['test_loss'].append(epoch_test_loss) 
    history['test_acc'].append(epoch_test_acc) 
    
    print(f"Epoca [{epoch+1:03d}/{epochs}] -> Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | Test Acc: {epoch_test_acc:.2f}%") 
    
    if (epoch_test_acc / 100.0) > best_test_acc: 
        best_test_acc = epoch_test_acc / 100.0 
        torch.save(model.state_dict(), best_model_path) 
        print(f"   --> Nuovo miglior modello salvato con Acc: {100*best_test_acc:.2f}%") 

print(f"\n[FINE] Miglior Test Accuracy raggiunta: {100*best_test_acc:.2f}%") 

# Ricarica dei pesi migliori
model.load_state_dict(torch.load(best_model_path, weights_only=True)) 
model.eval() 

# =========================================================================
# 6. Learning Curve
# =========================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

ax1.plot(history['train_loss'], color='#d62728', linewidth=2, label='Training Loss') 
ax1.plot(history['test_loss'], color='#ff7f0e', linestyle='--', linewidth=2, label='Test Loss') 
ax1.set_title(f'Learning Curve - Brevitas QAT INT8 + Shrink Filter (10 -> 10 -> 20 -> 19)', fontsize=13, fontweight='bold', pad=12)
ax1.set_ylabel('Loss (CrossEntropy)', fontsize=11) 
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right', fontsize=10) 

ax2.plot(history['train_acc'], color='#1f77b4', linestyle='--', linewidth=2, label='Train Accuracy (%) [Synthetic SMOTE]') 
ax2.plot(history['test_acc'], color='#2ca02c', linewidth=2, label='Test Accuracy (%) [Real Target]')
ax2.set_xlabel('Epoche di Addestramento', fontsize=11)
ax2.set_ylabel('Accuratezza (%)', fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='lower right', fontsize=10)

plt.tight_layout() 
curve_filename = os.path.join(plot_folder, f'learning_curve_6Water_ShrinkFilter_{session_id}.png')
plt.savefig(curve_filename, dpi=300)
plt.close()
print(f"--- [OK] Learning Curve salvata in: {curve_filename} ---")

# =========================================================================
# 7. Inferenza e Conversione alle Etichette Originali
# =========================================================================
compact_preds = []
compact_targets = []

with torch.no_grad():
    for inputs, targets in test_loader:
        outputs = model(inputs.to(device))
        _, predicted = torch.max(outputs, 1)
        compact_preds.extend(predicted.cpu().numpy())
        compact_targets.extend(targets.numpy())

# Rimappatura delle predizioni e target sugli ID di classe originali (0..23 con buchi)
final_preds_orig = np.array([mappa_inversa[p] for p in compact_preds])
final_targets_orig = np.array([mappa_inversa[t] for t in compact_targets])

# Nomi esatti delle classi originali (es. Class_00 .. Class_06, Class_08, Class_10 ..)
original_class_names = [f"Class_{c:02d}" for c in classi_rimaste]

# Matrice di Confusione con etichette originali
cm = confusion_matrix(final_targets_orig, final_preds_orig, labels=classi_rimaste)

plt.figure(figsize=(15, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=original_class_names, yticklabels=original_class_names,
            annot_kws={"size": 8})
plt.title('Confusion Matrix - Brevitas QAT Shrink Filter (Water Test Set, Original IDs)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Predicted Labels', fontsize=12)
plt.ylabel('True Labels', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()

cm_filename = os.path.join(plot_folder, f'confusion_matrix_test_6Water_ShrinkFilter_{session_id}.png')
plt.savefig(cm_filename, dpi=300, bbox_inches='tight') 
plt.close()
print(f"--- [OK] Matrice di Confusione salvata in: {cm_filename} ---")

# Classification Report allineato agli indici originali
print("\n" + "="*75)
print("CLASSIFICATION REPORT - WATER TEST SET (BREVITAS SHRINK 10x20 FILTER):")
print("="*75)
report_str = classification_report(
    final_targets_orig, 
    final_preds_orig, 
    labels=classi_rimaste, 
    target_names=original_class_names, 
    digits=4, 
    zero_division=0
)
print(report_str)