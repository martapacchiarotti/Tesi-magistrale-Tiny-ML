import matplotlib
matplotlib.use("TkAgg")   # Impostato prima di importare pyplot
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
torch.backends.cudnn.benchmark = True
import numpy as np
import pandas as pd
import sys
import os
import datetime
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Importiamo le tue utility da utils2.py
from utils2 import *
from logger_utils import *

# 1. Genera il timestamp UNICO per questa esecuzione
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")

model_folder = "../models"
log_folder = "../logs/water_baseline_experiment"

os.makedirs(model_folder, exist_ok=True)
os.makedirs(log_folder, exist_ok=True)

log_file = start_logging(prefix=f"esperimento_Water_FP32_BaseSmote_{session_id}")
best_model_path = os.path.join(model_folder, f'model_Water_FP32_BaseSmote_{session_id}.pth')

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 4. Load dataset Water
path_dataset_water = '../EIS_water/'
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_water_dataset(path_dataset_water)

num_features = x_train_np.shape[-1]
print(f"Configurazione Rete -> num_features={num_features}, num_classes={num_classes}")

# 5. Preprocessing standardizzato (Essenziale prima dello SMOTE)
scaler = StandardScaler()
x_train_np = scaler.fit_transform(x_train_np).astype('float32')
x_test_np = scaler.transform(x_test_np).astype('float32')

# 6. APPLICAZIONE DELLO SMOTE (Il cuore di questo test)
print(f"Distribuzione prima dello SMOTE: {np.bincount(y_train_np)}")
print("Applicazione dello SMOTE in corso... Potrebbe richiedere qualche secondo vista la mole di dati.")
smote = SMOTE(random_state=42)
x_train_resampled, y_train_resampled = smote.fit_resample(x_train_np, y_train_np)
print(f"Distribuzione dopo lo SMOTE: {np.bincount(y_train_resampled)}")

# Convertiamo le label in int64 per PyTorch CrossEntropyLoss
y_train_resampled = y_train_resampled.astype('int64')
y_test_np = y_test_np.astype('int64')

# 7. Definizione Architettura Float a 32-bit (Identica alla baseline precedente)
class MLP_32bit_Water_SMOTE(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 30),
            nn.ReLU(),
            nn.Linear(30, 50),
            nn.ReLU(),
            nn.Linear(50, num_classes)
        )
        
    def forward(self, x):
        return self.classifier(x)

model = MLP_32bit_Water_SMOTE(num_features, num_classes).to(device)

# 8. DataLoader (Sui dati bilanciati dallo SMOTE)
train_dataset = TensorDataset(torch.tensor(x_train_resampled), torch.tensor(y_train_resampled))
test_dataset = TensorDataset(torch.tensor(x_test_np), torch.tensor(y_test_np))

train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=4096, shuffle=False, pin_memory=True)

print("\n--- Stima Memoria Hardware Modello FP32 (Water Baseline Smote) ---")
total_model_bytes = estimate_model_memory(model, fixed_point_bits=8, binary_bits=1, bias_bits=16, bn_param_bits=0)


# 9. Ottimizzatore e Criterio
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop con salvataggio delle metriche
epochs = 30
best_test_acc = 0.0
history = {
    'train_loss': [], 
    'train_acc': [], 
    'test_loss': [], 
    'test_acc': []
    }


print("\n--- Inizio Addestramento con SMOTE Attivo ---")
for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    train_correct = 0
    total_train = 0
    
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
        
    train_loss /= total_train
    train_accuracy = train_correct / total_train
    
    # Validation step ad ogni epoca
    model.eval()
    test_loss = 0.0
    test_correct = 0
    total_test = 0
    all_preds = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == targets).sum().item()
            total_test += targets.size(0)
            if epoch == epochs - 1: # Raccoglie predizioni solo all'ultima epoca per il report finalissimo
                all_preds.extend(predicted.cpu().numpy())
                
                
    test_loss /= total_test
    test_accuracy = test_correct / total_test
    
    # Memorizza lo storico per i grafici
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_accuracy * 100)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(test_accuracy * 100)
    
    print(f"Epoca [{epoch+1:02d}/{epochs}] -> Train Loss: {train_loss:.4f} | Train Acc: {100*train_accuracy:.2f}% | Test Acc: {100*test_accuracy:.2f}%")
    
    
    # Verifica e salva il modello migliore
    if test_accuracy > best_test_acc:
        best_test_acc = test_accuracy
        torch.save(model.state_dict(), best_model_path)
        print(f"   --> Nuovo miglior modello salvato con Acc: {100*best_test_acc:.2f}%")

print(f"\n[FINE] Miglior Test Accuracy raggiunta: {100*best_test_acc:.2f}%")

# Ricarica dei pesi ottimali
model.load_state_dict(torch.load(best_model_path, weights_only=True))
model.eval()


# ============================================================
# GENERAZIONE GRAFICI DI CONVERGENZA
# ============================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Subplot Loss
ax1.plot(history['train_loss'], color='#d62728', linewidth=2, label='Training Loss')
ax1.plot(history['test_loss'], color='#ff7f0e', linestyle='--', linewidth=2, label='Test Loss')
ax1.set_title('Learning Curve - MLP FP32 Baseline Smote', fontsize=13, fontweight='bold', pad=12)
ax1.set_ylabel('Loss (CrossEntropy)', fontsize=11)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right', fontsize=10)

# Subplot Accuratezza
ax2.plot(history['train_acc'], color='#1f77b4', linestyle='--', linewidth=2, label='Train Accuracy (%)')
ax2.plot(history['test_acc'], color='#2ca02c', linewidth=2, label='Test Accuracy (%)')
ax2.set_xlabel('Epoche di Addestramento', fontsize=11)
ax2.set_ylabel('Accuratezza (%)', fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='lower right', fontsize=10)

plt.tight_layout()
curve_filename = os.path.join(log_folder, f'learning_curve_2Water_FP32_BaseSmote_{session_id}.png')
plt.savefig(curve_filename, dpi=300)
plt.close()
print(f"--- [OK] Learning Curve salvata in: {curve_filename} ---")


# ============================================================
# CLASSIFICATION REPORT E PLOT CONFUSION MATRIX GRAFICA
# ============================================================

final_preds = []


with torch.no_grad():
    for inputs, _ in test_loader:
        outputs = model(inputs.to(device))
        _, predicted = torch.max(outputs, 1)
        final_preds.extend(predicted.cpu().numpy())


# Genera i nomi delle classi in automatico dal numero trovato
class_names = [f"Class_{i:02d}" for i in range(num_classes)]


# Matrice di confusione disegnata in un grafico (Miglioria rispetto al semplice print a testo)
cm = confusion_matrix(y_test_np, final_preds)
plt.figure(figsize=(14, 11))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - MLP FP32 Baseline Smote (Water Test Set)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Predicted Labels', fontsize=12)
plt.ylabel('True Labels')
cm_filename = os.path.join(log_folder, f'confusion_matrix_test_2Water_FP32_BaseSmote_{session_id}.png')
plt.savefig(cm_filename, dpi=300, bbox_inches='tight')
print(f"--- Matrice di Confusione salvata graficamente in: {cm_filename} ---")


# =========================================================================
# 7. Classification Report Testuale (Terminale e File di Log)
# =========================================================================
print("\n" + "="*70)
print("CLASSIFICATION REPORT - WATER TEST SET (BASELINE + Smote):")
print("="*70)
report_str = classification_report(y_test_np, final_preds, target_names=class_names, digits=4,zero_division=0)
print(report_str)










"""
# ============================================================
# GENERAZIONE GRAFICI DI CONVERGENZA
# ============================================================
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.plot(history['train_loss'], color='red', label='Loss Training')
plt.plot(history['test_loss'], color='orange', linestyle='--', label='Loss Test')
plt.title(f'Convergenza Modello Water con SMOTE - ID: {session_id}')
plt.ylabel('Loss')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(history['train_acc'], color='blue', linestyle='--', label='Acc. Training')
plt.plot(history['test_acc'], color='green', label='Acc. Test')
plt.xlabel('Epoche')
plt.ylabel('Accuratezza (%)')
plt.legend()

plt.tight_layout()
plot_filename = f'learning_curve_water_smote_{session_id}.png'
plt.savefig(plot_filename, dpi=300)
print(f"--- Grafico di convergenza salvato in: {plot_filename} ---")

# ============================================================
# CLASSIFICATION REPORT E PLOT CONFUSION MATRIX GRAFICA
# ============================================================
model.load_state_dict(torch.load(best_model_path))
model.eval()

final_preds = []
with torch.no_grad():
    for inputs, _ in test_loader:
        outputs = model(inputs.to(device))
        _, predicted = torch.max(outputs, 1)
        final_preds.extend(predicted.cpu().numpy())

print("\n--- DETAILED CLASSIFICATION REPORT (WITH SMOTE) ---")
class_names = [f"Class_{i:02d}" for i in range(num_classes)]
print(classification_report(y_test_np, final_preds, target_names=class_names))

cm = confusion_matrix(y_test_np, final_preds)
plt.figure(figsize=(14, 11))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title(f'Confusion Matrix Grafica con SMOTE - Session: {session_id}')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
cm_filename = f'confusion_matrix_water_smote_{session_id}.png'
plt.savefig(cm_filename, dpi=300, bbox_inches='tight')
print(f"--- Matrice di Confusione salvata graficamente in: {cm_filename} ---")

# ============================================================
# INTERFACCIAMENTO CON ESTIMATE_MODEL_MEMORY (DA UTILS2)
# ============================================================
print("\n============================================================")
print("         CALCOLO FOOTPRINT TRAMITE UTILS2.ESTIMATE_MEMORY    ")
print("============================================================")
# Spostiamo temporaneamente il modello su CPU per garantire una lettura pulita dei parametri
total_model_bytes = estimate_model_memory(model.cpu(), verbose=True)
print(f"--> Delta vs Vincolo Target Aria (912B): +{total_model_bytes - 912} bytes")
print("============================================================")

# Ho rimosso stop_logging() per evitare il NameError finale riscontrato in precedenza
print("\n[LOG] Elaborazione terminata correttamente.")


"""