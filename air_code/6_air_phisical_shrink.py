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
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M") + "_StructuredShrink"
os.makedirs('../models', exist_ok=True)
os.makedirs('../plot', exist_ok=True)
log_file = start_logging(prefix=f"esperimento_MLP_Structured_{session_id}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Dataset
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')
num_features = x_train_np.shape[-1]
x_train = torch.tensor(x_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)
train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=1024, shuffle=False)

# 3. Architettura Originale (25 -> 50)
class MLP_Original(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.quant_input = qnn.QuantIdentity(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc1 = qnn.QuantLinear(num_features, 25, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu1 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc2 = qnn.QuantLinear(25, 50, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu2 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc3 = qnn.QuantLinear(50, num_classes, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant)

    def forward(self, x):
        x = self.relu1(self.fc1(self.quant_input(x)))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

# 4. Architettura Ridotta (Parametrica per Shrinking)
class MLP_Shrinked(nn.Module):
    def __init__(self, num_features, h1, h2, num_classes):
        super().__init__()
        self.quant_input = qnn.QuantIdentity(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc1 = qnn.QuantLinear(num_features, h1, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu1 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc2 = qnn.QuantLinear(h1, h2, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu2 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        self.fc3 = qnn.QuantLinear(h2, num_classes, bias=True, weight_quant=WeightQuant, bias_quant=BiasQuant)

    def forward(self, x):
        x = self.relu1(self.fc1(self.quant_input(x)))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

# 5. Esecuzione Esperimento
model = MLP_Original(num_features, num_classes).to(device)
history = {'train_loss': [], 'test_acc': []}

# Fase A: Training Base
print("--- Training Modello Originale (2012 Bytes) ---")
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)
for epoch in range(100):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(); loss = criterion(model(inputs), targets); loss.backward(); optimizer.step()

# Fase B: Structured Pruning & Shrinking
print("\n--- Applicazione Structured Pruning (40% neurons cut) ---")
# Identifichiamo i neuroni "deboli"
prune.ln_structured(model.fc1, name="weight", amount=0.4, n=2, dim=0)
prune.ln_structured(model.fc2, name="weight", amount=0.4, n=2, dim=0)

# Calcolo nuove dimensioni fisiche
h1_new = model.fc1.weight.shape[0] - int(model.fc1.weight.shape[0] * 0.4)
h2_new = model.fc2.weight.shape[0] - int(model.fc2.weight.shape[0] * 0.4)

# Creazione del modello piccolo
model_small = MLP_Shrinked(num_features, h1_new, h2_new, num_classes).to(device)

print(f"Architettura ridotta fisicamente: {num_features} -> {h1_new} -> {h2_new} -> {num_classes}")

# Fase C: Fine-tuning del modello ridotto
print("\n--- Fine-tuning Modello Ridotto ---")
optimizer_small = optim.AdamW(model_small.parameters(), lr=0.0005)
for epoch in range(150):
    model_small.train()
    r_loss = 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer_small.zero_grad()
        outputs = model_small(inputs)
        loss = criterion(outputs, targets)
        loss.backward(); optimizer_small.step()
        r_loss += loss.item()
    
    # Eval per grafico
    model_small.eval()
    t_corr = 0
    with torch.no_grad():
        for i, t in test_loader:
            i, t = i.to(device), t.to(device)
            p = torch.max(model_small(i), 1)[1]
            t_corr += (p == t).sum().item()
    
    history['train_loss'].append(r_loss/len(train_loader))
    history['test_acc'].append(100 * t_corr / len(x_test_np))

# 6. Report Finale Memoria
print("\n" + "="*50)
print("ESTIMATION MEMORIA MODELLO RIDOTTO:")
estimate_model_memory(model_small, fixed_point_bits=8, binary_bits=1, bias_bits=16, bn_param_bits=0)
print("="*50)

# 7. Plotting & Confusion Matrix
plt.figure(figsize=(10, 5))
plt.plot(history['test_acc'], label='Accuratezza Test (Fine-tuning)')
plt.title(f'Convergenza Modello Ridotto - {h1_new}x{h2_new} neurons')
plt.xlabel('Epoche Fine-tuning'); plt.ylabel('%'); plt.legend()
plt.savefig(f'../learning_curve_shrinked_{session_id}.png')

class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3','Class_4','Class_5']
evaluate_model(model_small, test_loader, device, class_names)