import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.utils.prune as prune 
torch.backends.cudnn.benchmark = True
import numpy as np
import pandas as pd
import os
import datetime
from utils2 import *
from logger_utils import *

import brevitas.nn as qnn
from brevitas.quant import Int8WeightPerTensorFloat as WeightQuant 
from brevitas.quant import Int16Bias as BiasQuant
from brevitas.quant import Int8ActPerTensorFloat as ActQuant 

# 1. Configurazione Sessione
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M") + "_GlobalPruning"
os.makedirs('../models', exist_ok=True)
os.makedirs('../plot', exist_ok=True)
log_file = start_logging(prefix=f"esperimento_MLP_GlobalPruning_{session_id}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Caricamento Dataset
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')
num_features = x_train_np.shape[-1]

x_train = torch.tensor(x_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=1024, shuffle=False)

# 3. Architettura
class MLP_8bit_Global(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()    
        self.quant_input = qnn.QuantIdentity(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)  
        self.fc1 = qnn.QuantLinear(num_features, 25, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu1 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc2 = qnn.QuantLinear(25, 50, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu2 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc3 = qnn.QuantLinear(50, num_classes, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant)
        
    def forward(self, x):
        x = self.quant_input(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x

model = MLP_8bit_Global(num_features, num_classes).to(device)



# global pruning
def apply_global_pruning(model, amount=0.3):
    parameters_to_prune = ((model.fc1, 'weight'), (model.fc2, 'weight'), (model.fc3, 'weight'))
    prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in parameters_to_prune:
        prune.remove(module, name)
    print(f"\n[PRUNING] Applicato Global Pruning del {amount*100}%")


#opzione puning strutturato per risparmiare memoria nel layer interno
def apply_structured_pruning(model, amount=0.3):
    """
    Applica lo Structured Pruning ai layer interni.
    Rimuove interi neuroni basandosi sulla norma L2 dei loro pesi.
    """
    # Applichiamo il pruning ai layer nascosti (fc1 e fc2)
    # n_dim=0 indica che pruniamo i neuroni in uscita (output units)
    prune.ln_structured(model.fc1, name="weight", amount=amount, n=2, dim=0)
    prune.ln_structured(model.fc2, name="weight", amount=amount, n=2, dim=0)
    
    # Rendiamo il pruning permanente per poter vedere il risparmio di memoria
    prune.remove(model.fc1, 'weight')
    prune.remove(model.fc2, 'weight')
    
    print(f"\n[STRUCTURED PRUNING] Rimosso il {amount*100}% dei neuroni nei layer fc1 e fc2")

# 4. History Setup
history = {'train_loss': [], 'train_acc': [], 'test_acc': []}

# 5. Fase 1: Training Standard (300 epoche)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)
epochs_pre = 300

print(f"Inizio Training iniziale ({epochs_pre} epoche)...")
for epoch in range(epochs_pre):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == targets).sum().item()
        total += targets.size(0)
    
    model.eval()
    test_correct = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == targets).sum().item()
    
    history['train_loss'].append(running_loss/total)
    history['train_acc'].append(100 * correct / total)
    history['test_acc'].append(100 * test_correct / len(x_test_np))
    
    if (epoch+1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{epochs_pre}] Loss: {running_loss/total:.4f} Test Acc: {history['test_acc'][-1]:.2f}%")

# 6. Fase 2: Pruning e Fine-Tuning (100 epoche)
#apply_global_pruning(model, amount=0.3)
apply_structured_pruning(model, amount=0.3)
optimizer = optim.AdamW(model.parameters(), lr=0.0001)
epochs_fine = 100

print(f"Inizio Fine-tuning ({epochs_fine} epoche)...")
for epoch in range(epochs_fine):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == targets).sum().item()
        total += targets.size(0)

    model.eval()
    test_correct = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == targets).sum().item()

    history['train_loss'].append(running_loss/total)
    history['train_acc'].append(100 * correct / total)
    history['test_acc'].append(100 * test_correct / len(x_test_np))

    if (epoch+1) % 20 == 0:
        print(f"Fine-tuning [{epoch+1}/{epochs_fine}] Loss: {running_loss/total:.4f} Test Acc: {history['test_acc'][-1]:.2f}%")

# 7. Risultati Finali e Memoria
print("\n--- RISULTATI FINALI ---")
estimate_model_memory(model, fixed_point_bits=8, binary_bits=1, bias_bits=16, bn_param_bits=0)

# 8. Plotting (Uniformato agli altri modelli)
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.plot(history['train_loss'], color='red', label='Loss Training')
plt.axvline(x=epochs_pre, color='gray', linestyle='--', label='Pruning Point')
plt.title(f'Convergenza Modello Global Pruning - ID: {session_id}')
plt.ylabel('Loss')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(history['train_acc'], color='blue', linestyle='--', label='Acc. Training')
plt.plot(history['test_acc'], color='green', label='Acc. Test')
plt.axvline(x=epochs_pre, color='gray', linestyle='--', label='Pruning Point')
plt.xlabel('Epoche (Training + Fine-tuning)')
plt.ylabel('Accuratezza (%)')
plt.legend()

plt.tight_layout()
plot_filename = f'../learning_curve_{session_id}.png'
plt.savefig(plot_filename)
print(f"--- Grafico di convergenza salvato in: {plot_filename} ---")

# 9. Confusion Matrix
class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3','Class_4','Class_5']
print("Confusion Matrix on test: ")
evaluate_model(model, test_loader, device, class_names)