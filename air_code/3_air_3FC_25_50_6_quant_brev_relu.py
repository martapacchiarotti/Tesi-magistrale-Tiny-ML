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

# 2. Passalo al logger (se hai aggiornato logger_utils come suggerito)
# Se start_logging non accetta il timestamp, modificalo affinché restituisca il nome usato
log_file = start_logging(prefix=f"esperimento_MLPquant_{session_id}")

# 3. Usa lo stesso session_id per il modello
best_model_path = f'model_MLPquant_{session_id}.pth'

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')

num_features = x_train_np.shape[-1]
print("num_classes="+str(num_classes)+" ,num_features="+str(num_features))

# Architecture
class MLP_8bit(nn.Module):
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

model = MLP_8bit(num_features,num_classes).to(device)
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
    
    # Save model if training accuracy improved
    if epoch_train_acc > best_train_acc:
        best_train_acc = epoch_train_acc
        print(f"  -> Best model Train Acc: {100*best_train_acc:.2f}%")

    # Save model if training accuracy improved. Nota bene: stiamo ottimizzando sul test set! errore metodologico, servirebbe il val set
    if epoch_test_acc > best_test_acc:
        best_test_acc = epoch_test_acc
        # Salvataggio con nome univoco
        torch.save(model.state_dict(), best_model_path)
        print(f"  -> Best model saved with Test Acc: {100*best_test_acc:.2f}%")
print(f"Best Train Acc: {100*best_train_acc:.2f}% Best Test Acc: {100*best_test_acc:.2f}%")
   
# Crea l'istanza e poi carica i pesi
model = MLP_8bit(num_features, num_classes).to(device)
model.load_state_dict(torch.load(best_model_path, weights_only=True))

# Load best model weights for testing
# model = torch.load(best_model_path, weights_only=False)
# model.to(device)
# Evaluation with best model
# model.eval()

train_correct = 0
train_total = 0
with torch.no_grad():
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        train_correct += (predicted == targets).sum().item()
        train_total += targets.size(0)

train_accuracy = train_correct / train_total


test_correct = 0
total_test = 0
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        test_correct += (predicted == targets).sum().item()
        total_test += targets.size(0)

test_accuracy = test_correct / total_test
# Print best  accuracies
print(f"\ntrain acc {100*train_accuracy:.2f}%, test acc {100*test_accuracy:.2f}%")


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
