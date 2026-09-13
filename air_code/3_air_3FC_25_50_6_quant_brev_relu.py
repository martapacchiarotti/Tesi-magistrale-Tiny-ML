import matplotlib
matplotlib.use("TkAgg")   # must be before importing pyplot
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
from utils2 import *
from logger_utils import *

import brevitas.nn as qnn
from brevitas.quant import Int8WeightPerTensorFloat as WeightQuant # Definiamo il tipo di quantizzazione
from brevitas.quant import Int16Bias as BiasQuant
from brevitas.quant import Int8ActPerTensorFloat as ActQuant # <--- Aggiungi questo per l'input

# 1. Genera il timestamp UNICO per questa esecuzione
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")
log_folder = "../logs/qat_experiment"
model_folder = "../models"
os.makedirs(log_folder, exist_ok=True)
os.makedirs(model_folder, exist_ok=True)

# 2. Passalo al logger (se hai aggiornato logger_utils come suggerito)
# Se start_logging non accetta il timestamp, modificalo affinché restituisca il nome usato
log_file = start_logging(prefix=f"esperimento_MLP_FullInt_QAT_{session_id}")
best_model_path = os.path.join(model_folder, f'model_MLP_FullInt_QAT_{session_id}.pth')

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')

num_features = x_train_np.shape[-1]
print("num_classes="+str(num_classes)+" ,num_features="+str(num_features))

# Architecture
class MLP_FullInt_QAT(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()    

        #  Definiamo un quantizzatore per l'input. 
        # Questo fornisce lo "scale factor" necessario ai bias successivi.
        self.quant_input = qnn.QuantIdentity(act_quant=ActQuant, return_quant_tensor=True)  
        # Sostituiamo nn.Linear con qnn.QuantLinear
        # Aggiungiamo bias_quant=BiasQuant a ogni layer
        self.fc1 = qnn.QuantLinear(num_features, 25, bias=True, 
                                   weight_quant=WeightQuant, bias_quant=BiasQuant)
        self.relu1 = qnn.QuantReLU(act_quant=ActQuant, return_quant_tensor=True)
        self.fc2 = qnn.QuantLinear(25, 50, bias=True, 
                                   weight_quant=WeightQuant, bias_quant=BiasQuant)
        self.relu2 = qnn.QuantReLU(act_quant=ActQuant, return_quant_tensor=True)
        self.fc3 = qnn.QuantLinear(50, num_classes, bias=True, 
                                   weight_quant=WeightQuant, bias_quant=BiasQuant)
        
    def forward(self, x):
        #  Passa l'input attraverso il quantizzatore
        x = self.quant_input(x)


        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

model = MLP_FullInt_QAT(num_features,num_classes).to(device)
print("\n--- Stima Memoria Hardware Modello Full Integer (Brevitas QAT) ---")
estimate_model_memory(model,fixed_point_bits=8,binary_bits=1,bias_bits=16,bn_param_bits=0)

# Training setup
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)

# Preparation of tensors
x_train = torch.tensor(x_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=1024, shuffle=False)

# Training loop with best model saving
epochs =300
best_train_acc = 0.0
best_test_acc = 0.0
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
best_model_path = f'../models/model_MLPquant_bias_{timestamp}.pth'
# best_model_path = 'best_model.pth'

print("test with ="+str(epochs)+" epochs")
history = {
        'train_loss': [],
        'train_acc': [],
        'test_acc': []
}

print(f"\n--- Inizio Addestramento Full-INT QAT ({epochs} epoche) ---")
for epoch in range(epochs):

    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        
        # Apply constraints after step (mimicking Keras); it will be applied only on first layer.
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == targets).sum().item()
        total += targets.size(0)
    
    epoch_train_acc = correct / total

    model.eval()
    test_correct = 0
    total_test = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == targets).sum().item()
            total_test += targets.size(0)
    epoch_test_acc = test_correct / total_test
    # ... (fine del calcolo delle accuratezze nell'epoca)
    history['train_loss'].append(running_loss/total)
    history['train_acc'].append(100 * epoch_train_acc)
    history['test_acc'].append(100 * epoch_test_acc)
    print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/total:.4f} Train Acc: {100*epoch_train_acc:.2f}% Test Acc: {100*epoch_test_acc:.2f}%")
    
    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:03d}/{epochs}] Loss: {running_loss/total:.4f} | Train Acc: {100*epoch_train_acc:.2f}% | Test Acc: {100*epoch_test_acc:.2f}%")
    
    if epoch_train_acc > best_train_acc:
        best_train_acc = epoch_train_acc

    if epoch_test_acc > best_test_acc:
        best_test_acc = epoch_test_acc
        torch.save(model.state_dict(), best_model_path)

print(f"\nTraining Concluso. Best Train Acc: {100*best_train_acc:.2f}% | Best Test Acc: {100*best_test_acc:.2f}%")

# Ricarica dei migliori pesi salvati
model.load_state_dict(torch.load(best_model_path, weights_only=True))
model.eval()

# =========================================================================
# 5. Generazione & Salvataggio Learning Curve (Grafico Parlante)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Subplot Loss
ax1.plot(history['train_loss'], color='#d62728', linewidth=2, label='Training Loss')
ax1.set_title('Learning Curve - Full Integer Brevitas QAT (Weights INT8, Activations INT8, Bias INT16)', fontsize=12, fontweight='bold', pad=12)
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
curve_filename = os.path.join(log_folder, f'learning_curve_3air_FullInt_QAT_{session_id}.png')
plt.savefig(curve_filename, dpi=300)
plt.close()
print(f"--- [OK] Learning Curve salvata in: {curve_filename} ---")

# =========================================================================
# 6. Generazione & Salvataggio Matrici di Confusione (Train & Test)
# =========================================================================
class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3', 'Class_4', 'Class_5']

# 6.1 Matrice di Confusione - TRAINING SET
all_preds_train = []
all_targets_train = []
with torch.no_grad():
    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        preds = torch.max(outputs, 1)[1]
        all_preds_train.extend(preds.cpu().numpy())
        all_targets_train.extend(targets.numpy())

cm_train = confusion_matrix(all_targets_train, all_preds_train)

plt.figure(figsize=(10, 8))
sns.heatmap(cm_train, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, cbar=True)
plt.title('Confusion Matrix - Full Integer Brevitas QAT (Training Set)', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Predicted Labels', fontsize=11)
plt.ylabel('True Labels', fontsize=11)
plt.tight_layout()

cm_train_filename = os.path.join(log_folder, f'confusion_matrix_3air_train_FullInt_QAT_{session_id}.png')
plt.savefig(cm_train_filename, dpi=300)
plt.close()
print(f"--- [OK] Confusion Matrix (Train) salvata in: {cm_train_filename} ---")

# 6.2 Matrice di Confusione - TEST SET
all_preds_test = []
all_targets_test = []
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        preds = torch.max(outputs, 1)[1]
        all_preds_test.extend(preds.cpu().numpy())
        all_targets_test.extend(targets.numpy())

cm_test = confusion_matrix(all_targets_test, all_preds_test)

plt.figure(figsize=(10, 8))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, cbar=True)
plt.title('Confusion Matrix - Full Integer Brevitas QAT (Test Set)', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Predicted Labels', fontsize=11)
plt.ylabel('True Labels', fontsize=11)
plt.tight_layout()

cm_test_filename = os.path.join(log_folder, f'confusion_matrix_3air_test_FullInt_QAT_{session_id}.png')
plt.savefig(cm_test_filename, dpi=300)
plt.close()
print(f"--- [OK] Confusion Matrix (Test) salvata in: {cm_test_filename} ---")

# Classification Report stampato su log
print("\n" + "="*60)
print("Classification Report - Training Set:")
evaluate_model(model, train_loader, device, class_names)

print("\n" + "="*60)
print("Classification Report - Test Set:")
evaluate_model(model, test_loader, device, class_names)


"""
# Generazione del grafico di convergenza
plt.subplot(2, 1, 1)
plt.plot(history['train_loss'], color='red', label='Loss Training')
plt.title(f'Convergenza Modello - ID: {session_id}')
plt.ylabel('Loss')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(history['train_acc'], color='blue', linestyle='--', label='Acc. Training')
plt.plot(history['test_acc'], color='green', label='Acc. Test')
plt.xlabel('Epoche')
plt.ylabel('Accuratezza (%)')
plt.legend()

plt.tight_layout()
# Salvataggio del grafico con lo stesso session_id del log e del modello
plot_filename = f'../plot/learning_curve_{session_id}.png'
plt.savefig(plot_filename)
print(f"--- Grafico di convergenza salvato in: {plot_filename} ---")

# Replace this with your actual class names list
class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3','Class_4','Class_5']
print("Confusion Matrix and per class accuracy on training:")
conf_matrix = evaluate_model(model, train_loader, device, class_names)
print("Confusion Matrix and per class accuracy on test: ")
conf_matrix = evaluate_model(model, test_loader, device, class_names)
"""