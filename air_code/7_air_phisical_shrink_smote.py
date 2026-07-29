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

# --- LIBRERIE PER BILANCIAMENTO ---
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from collections import Counter


import brevitas.nn as qnn
from brevitas.quant import Int8WeightPerTensorFloat as WeightQuant 
from brevitas.quant import Int16Bias as BiasQuant
from brevitas.quant import Int8ActPerTensorFloat as ActQuant 

# 1. Configurazione Sessione
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M") + "_Shrink_SMOTE"
os.makedirs('../models', exist_ok=True)
os.makedirs('../plot', exist_ok=True)
log_file = start_logging(prefix=f"esperimento_MLP_SMOTE_{session_id}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Caricamento Dataset e Bilanciamento
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')
num_features = x_train_np.shape[-1]

print(f"Distribuzione originale Train: {Counter(y_train_np)}")

# Applicazione SMOTE (solo sul Train per evitare data leakage)
# k_neighbors=5 è lo standard per creare campioni sintetici plausibili

# scelta tra smoote e smote tomek

smote = SMOTE(random_state=42)
#smote = SMOTETomek(random_state=42)


x_train_resampled, y_train_resampled = smote.fit_resample(x_train_np, y_train_np)

print(f"Distribuzione dopo SMOTE: {Counter(y_train_resampled)}")

# Conversione in Tensor
x_train = torch.tensor(x_train_resampled, dtype=torch.float32)
y_train = torch.tensor(y_train_resampled, dtype=torch.long)
x_test = torch.tensor(x_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=1024, shuffle=False)

# 3. Architetture (Originale e Ridotta)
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

# 4. Fase A: Training Modello Originale (Dataset Bilanciato)
model = MLP_Original(num_features, num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)
history = {'train_loss': [], 'test_acc': []}

print("\n--- Training iniziale su dati bilanciati SMOTE ---")
for epoch in range(100):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()

# 5. Fase B: Pruning e Shrinking
print("\n--- Applicazione Structured Pruning (40%) ---")
prune.ln_structured(model.fc1, name="weight", amount=0.4, n=2, dim=0)
prune.ln_structured(model.fc2, name="weight", amount=0.4, n=2, dim=0)

h1_new = model.fc1.weight.shape[0] - int(model.fc1.weight.shape[0] * 0.4)
h2_new = model.fc2.weight.shape[0] - int(model.fc2.weight.shape[0] * 0.4)

model_small = MLP_Shrinked(num_features, h1_new, h2_new, num_classes).to(device)
print(f"Nuova Architettura Fisica: {num_features} -> {h1_new} -> {h2_new} -> {num_classes}")

# 6. Fase C: Fine-tuning (Essenziale dopo lo SMOTE)
print("\n--- Fine-tuning Modello Ridotto ---")
optimizer_small = optim.AdamW(model_small.parameters(), lr=0.0005)
for epoch in range(150):
    model_small.train()
    r_loss = 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer_small.zero_grad()
        loss = criterion(model_small(inputs), targets)
        loss.backward()
        optimizer_small.step()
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

# 7. Report Finale
print("\n" + "="*50)
print("REPORT MEMORIA FINALE (SMOTE + SHRINK):")
estimate_model_memory(model_small, fixed_point_bits=8, binary_bits=1, bias_bits=16, bn_param_bits=0)
print("="*50)

# 7. Plotting & Confusion Matrix
plt.figure(figsize=(10, 5))
plt.plot(history['test_acc'], label='Accuratezza Test (Fine-tuning)')
plt.title(f'Convergenza Modello Ridotto - {h1_new}x{h2_new} neurons')
plt.xlabel('Epoche Fine-tuning'); plt.ylabel('%'); plt.legend()
plt.savefig(f'../learning_curve_shrinked_smote_{session_id}.png')

class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3','Class_4','Class_5']
evaluate_model(model_small, test_loader, device, class_names)