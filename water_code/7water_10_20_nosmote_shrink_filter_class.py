import matplotlib
matplotlib.use("TkAgg")   # Configurato prima di importare pyplot
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
torch.backends.cudnn.benchmark = True
import brevitas.nn as qnn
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

# 1. Genera il timestamp UNICO per questa sessione
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")

# 2. Setup del Logger Duplex (Prefix specifico per lo Shrinking)
log_file = start_logging(prefix=f"esperimento_Water_Shrinking_{session_id}")

# 3. Path per salvare il modello compresso migliore
best_model_path = f'model_Water_Shrinking_{session_id}.pth'

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 4. Load dataset Water
path_dataset_water = '../EIS_water/'
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_water_dataset(path_dataset_water)


# ============================================================
# FILTRAGGIO CLASSI VUOTE (SUGGERIMENTO PROFESSORE)
# ============================================================
classi_da_escludere = [7, 9, 11, 12, 16, 24]
print(f"\n[INFO] Esclusione delle classi vuote nel test dal training: {classi_da_escludere}")

# Creiamo una maschera booleana per tenere solo le classi valide nel training
maschera_treno = ~np.isin(y_train_np, classi_da_escludere)
x_train_np = x_train_np[maschera_treno]
y_train_np = y_train_np[maschera_treno]

# Rimappiamo le etichette per evitare "buchi" nell'indice delle classi (da 0 a 18)
# Questo è fondamentale per la Cross-Entropy di PyTorch!
classi_rimaste = sorted(list(set(np.unique(y_train_np)).union(set(np.unique(y_test_np)))))
mappa_classi = {vecchia_cls: nuova_cls for nuova_cls, vecchia_cls in enumerate(classi_rimaste)}

y_train_np = np.array([mappa_classi[c] for c in y_train_np])
y_test_np = np.array([mappa_classi[c] for c in y_test_np])

# Aggiorniamo il numero effettivo di classi da passare alla rete
num_classes = len(classi_rimaste)
print(f"Nuovo numero di classi attive nel modello: {num_classes}")
print(f"Distribuzione Training Filtrata: {np.bincount(y_train_np)}")
# ============================================================
num_features = x_train_np.shape[-1]
print(f"Configurazione Rete -> num_features={num_features}, num_classes={num_classes}")

# 5. Preprocessing standardizzato
scaler = StandardScaler()
x_train_np = scaler.fit_transform(x_train_np).astype('float32')
x_test_np = scaler.transform(x_test_np).astype('float32')

# 6. APPLICAZIONE DELLO SMOTE

# commentata
#print(f"Distribuzione prima dello SMOTE: {np.bincount(y_train_np)}")
#print("Applicazione dello SMOTE in corso...")
#smote = SMOTE(random_state=42)
#x_train_resampled, y_train_resampled = smote.fit_resample(x_train_np, y_train_np)
#print(f"Distribuzione dopo lo SMOTE: {np.bincount(y_train_resampled)}")

# Convertiamo le etichette per PyTorch
x_train_resampled, y_train_resampled = x_train_np, y_train_np
y_train_resampled = y_train_resampled.astype('int64')
y_test_np = y_test_np.astype('int64')


# 7. DEFINIZIONE DELL'ARCHITETTURA COMPRESSA (SHRINKING STRUTTURALE)
# Passiamo da (30, 50) a (10, 16) neuroni nascosti per forzare il modello sotto 1 KB
class MLP_TinyDL_Water_762B(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        
        # Strato 1: 10 -> 10 neuroni
        self.fc1 = qnn.QuantLinear(num_features, 10, weight_bit_width=8, bias=True)
        self.relu1 = qnn.QuantReLU(act_bit_width=8)
        
        # Strato 2: 10 -> 16 neuroni
        self.fc2 = qnn.QuantLinear(10, 20, weight_bit_width=8, bias=True)
        self.relu2 = qnn.QuantReLU(act_bit_width=8)
        
        # Strato 3 (Output): 16 -> 25 classi
        self.fc3 = qnn.QuantLinear(20, num_classes, weight_bit_width=8, bias=True)
        
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x

model = MLP_TinyDL_Water_762B(num_features, num_classes).to(device)

# 8. DataLoader
train_dataset = TensorDataset(torch.tensor(x_train_resampled), torch.tensor(y_train_resampled))
test_dataset = TensorDataset(torch.tensor(x_test_np), torch.tensor(y_test_np))

train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=4096, shuffle=False, pin_memory=True)

# 9. Optimizzatore e Criterio
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop
epochs = 100
history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
best_test_acc = 0.0

print("\n--- Inizio Addestramento Compresso (Brevitas QAT + Shrinking) ---")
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
    
    # Validation step
    model.eval()
    test_loss = 0.0
    test_correct = 0
    total_test = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == targets).sum().item()
            total_test += targets.size(0)
                
    test_loss /= total_test
    test_accuracy = test_correct / total_test
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_accuracy * 100)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(test_accuracy * 100)
    
    print(f"Epoca [{epoch+1:02d}/{epochs}] -> Train Loss: {train_loss:.4f} | Train Acc: {100*train_accuracy:.2f}% | Test Acc: {100*test_accuracy:.2f}%")
    
    if test_accuracy > best_test_acc:
        best_test_acc = test_accuracy
        torch.save(model.state_dict(), best_model_path)
        print(f"   --> Nuovo miglior modello compresso salvato con Acc: {100*best_test_acc:.2f}%")

print(f"\n[FINE] Miglior Test Accuracy raggiunta sotto 1KB: {100*best_test_acc:.2f}%")

# ============================================================
# GENERAZIONE GRAFICI DI CONVERGENZA
# ============================================================
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.plot(history['train_loss'], color='red', label='Loss Training')
plt.plot(history['test_loss'], color='orange', linestyle='--', label='Loss Test')
plt.title(f'Convergenza Modello TinyDL Fiter Classes - ID: {session_id}')
plt.ylabel('Loss')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(history['train_acc'], color='blue', linestyle='--', label='Acc. Training')
plt.plot(history['test_acc'], color='green', label='Acc. Test')
plt.xlabel('Epoche')
plt.ylabel('Accuratezza (%)')
plt.legend()

plt.tight_layout()
plot_filename = f'learning_curve_water_shrinking_filter_{session_id}.png'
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

print("\n--- DETAILED CLASSIFICATION REPORT (TINYDL 762B) ---")
class_names = [f"Class_{i:02d}" for i in range(num_classes)]
print(classification_report(y_test_np, final_preds, target_names=class_names))

cm = confusion_matrix(y_test_np, final_preds)
plt.figure(figsize=(14, 11))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title(f'Confusion Matrix TinyDL Filter Class con SMOTE - Session: {session_id}')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
cm_filename = f'confusion_matrix_water_shrinking_filter_{session_id}.png'
plt.savefig(cm_filename, dpi=300, bbox_inches='tight')
print(f"--- Matrice di Confusione salvata graficamente in: {cm_filename} ---")

# ============================================================
# INTERFACCIAMENTO CON ESTIMATE_MODEL_MEMORY (DA UTILS2)
# ============================================================
print("\n============================================================")
print("         CALCOLO FOOTPRINT TRAMITE UTILS2.ESTIMATE_MEMORY    ")
print("============================================================")
total_model_bytes = estimate_model_memory(model.cpu(), fixed_point_bits=8, bias_bits=16, verbose=True)
print(f"--> RISULTATO FINALE vs Vincolo Aria (912B): {total_model_bytes - 912} bytes")
print("============================================================")

print("\n[LOG] Elaborazione terminata correttamente.")