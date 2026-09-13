import os
import sys
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import datetime
import matplotlib.pyplot as plt
import brevitas.nn as qnn
from brevitas.quant import Int8WeightPerTensorFloat as WeightQuant 
from brevitas.quant import Int16Bias as BiasQuant
from brevitas.quant import Int8ActPerTensorFloat as ActQuant 

# Importa le tue utility (assicurati che i file siano nella stessa cartella)
from utils2 import *
from logger_utils import *

# 1. Configurazione Sessione e Logging
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M") + "_PCA_Pruned"
log_file = start_logging(prefix=f"esperimento_MLP_quant_PCA_{session_id}")
log_folder = "../logs/pca_experiment"
os.makedirs(log_folder, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Caricamento Dataset e PRUNING delle Feature
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')

# --- LOGICA DI PRUNING BASATA SU PCA ---
# Escludiamo Feature 10 e 11 (le ultime due, visto che ne hai 12 totali)
# Se la numerazione partiva da 0, eliminiamo gli indici 10 e 11.
features_to_keep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] 
x_train_pruned = x_train_np[:, features_to_keep]
x_test_pruned = x_test_np[:, features_to_keep]

num_features = x_train_pruned.shape[-1]
print(f"--- ANALISI PCA APPLICATA ---")
print(f"Feature Originali: 12 | Feature Post-Pruning: {num_features}")
print(f"Feature rimosse: 10, 11 (minore varianza spiegata)")

# 3. Preparazione DataLoader
train_dataset = TensorDataset(torch.Tensor(x_train_pruned), torch.LongTensor(y_train_np))
test_dataset = TensorDataset(torch.Tensor(x_test_pruned), torch.LongTensor(y_test_np))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 4. Architettura Quantizzata e Pruned
class MLP_Quant_PCA(nn.Module):
    def __init__(self, num_features, num_classes):
        super(MLP_Quant_PCA, self).__init__()
        
        # 1. Quantizzazione Input: fondamentale per definire la scala iniziale
        self.input_quant = qnn.QuantIdentity(
            bit_width=8, 
            return_quant_tensor=True # Questo passa la 'scale' ai layer successivi
        )
        
        # 2. Layer 1
        self.fc1 = qnn.QuantLinear(
            num_features, 25, bias=True, 
            weight_quant=WeightQuant, 
            bias_quant=BiasQuant,
            return_quant_tensor=True # Passa il tensore quantizzato alla ReLU
        )
        self.relu1 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        
        # 3. Layer 2
        self.fc2 = qnn.QuantLinear(
            25, 50, bias=True, 
            weight_quant=WeightQuant, 
            bias_quant=BiasQuant,
            return_quant_tensor=True
        )
        self.relu2 = qnn.QuantReLU(bit_width=8, act_quant=ActQuant, return_quant_tensor=True)
        
        # 4. Layer 3 (Output): Qui di solito non serve return_quant_tensor=True 
        # perché andiamo in CrossEntropyLoss che accetta float
        self.fc3 = qnn.QuantLinear(
            50, num_classes, bias=True, 
            weight_quant=WeightQuant, 
            bias_quant=BiasQuant
        )

    def forward(self, x):
        # Assicurati che l'input sia float32 prima della quantizzazione
        x = self.input_quant(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x

model = MLP_Quant_PCA(num_features, num_classes).to(device)
estimate_model_memory(model, fixed_point_bits=8, binary_bits=1, bias_bits=16, bn_param_bits=0)
# 5. Training Loop (Semplificato per brevità)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# --- LOGICA DI PRUNING BASATA SU PCA (INTEGRATA) ---
# Escludiamo Feature 10 e 11 basandoci sui risultati della tua analisi
features_to_keep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] 
x_train_pruned = x_train_np[:, features_to_keep]
x_test_pruned = x_test_np[:, features_to_keep]

num_features = x_train_pruned.shape[-1] # Sarà 10
print(f"--- CONFIGURAZIONE PRUNING ---")
print(f"Input dimension ridotta da 12 a {num_features} (Feature 10 e 11 rimosse)")

# 1. Preparation of tensors (con dati Pruned)
x_train = torch.tensor(x_train_pruned, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)
x_test = torch.tensor(x_test_pruned, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.long)

# Nota: Manteniamo i batch_size originali per il confronto
train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=512, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=1024, shuffle=False)

# 2. Training loop configuration
epochs = 300
best_train_acc = 0.0
best_test_acc = 0.0
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
# Aggiungiamo 'pruned' al nome del file per non sovrascrivere gli altri modelli
best_model_path = f'../models/model_MLPquant_PCA_pruned_{timestamp}.pth'

print(f"Test with {epochs} epochs - PCA Pruned Model")
history = {
        'train_loss': [],
        'train_acc': [],
        'test_acc': []
}

# 3. Training Loop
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
    
    history['train_loss'].append(running_loss/total)
    history['train_acc'].append(100 * epoch_train_acc)
    history['test_acc'].append(100 * epoch_test_acc)
    
    if (epoch + 1) % 10 == 0 or epoch == 0: # Print ogni 10 epoche per pulizia
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/total:.4f} Train Acc: {100*epoch_train_acc:.2f}% Test Acc: {100*epoch_test_acc:.2f}%")
    
    # Save model if training accuracy improved
    if epoch_train_acc > best_train_acc:
        best_train_acc = epoch_train_acc

    # Save best model based on Test Accuracy (come nel tuo script originale)
    if epoch_test_acc > best_test_acc:
        best_test_acc = epoch_test_acc
        torch.save(model.state_dict(), best_model_path)
        print(f"  -> New Best Test Acc: {100*best_test_acc:.2f}% (Model Saved)")

print(f"Final Best Train Acc: {100*best_train_acc:.2f}% Best Test Acc: {100*best_test_acc:.2f}%")

# 4. Caricamento del modello migliore per valutazione finale
# Assicurati che la classe si chiami MLP_Quant_PCA come definito prima
model.load_state_dict(torch.load(best_model_path, weights_only=True))
model.eval()

# Valutazione finale su Train e Test
def get_final_accuracy(loader):
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
    return correct / total

train_accuracy = get_final_accuracy(train_loader)
test_accuracy = get_final_accuracy(test_loader)

print(f"\nRISULTATI FINALI (Best Model):")
print(f"Train Acc: {100*train_accuracy:.2f}%, Test Acc: {100*test_accuracy:.2f}%")

# 5. Generazione Grafici (Identici all'originale)
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.plot(history['train_loss'], color='red', label='Loss Training')
plt.title(f'Convergenza Modello Pruned (10 feat)')
plt.ylabel('Loss')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(history['train_acc'], color='blue', linestyle='--', label='Acc. Training')
plt.plot(history['test_acc'], color='green', label='Acc. Test')
plt.xlabel('Epoche')
plt.ylabel('Accuratezza (%)')
plt.legend()

plt.tight_layout()
plot_filename = f'../learning_curve_PCA_PRUNED_{session_id}.png'
plt.savefig(plot_filename)
print(f"--- Grafico di convergenza salvato in: {plot_filename} ---")




# 6. Confusion Matrix
class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3','Class_4','Class_5']
print("\nConfusion Matrix - Training Set:")
evaluate_model(model, train_loader, device, class_names)
print("\nConfusion Matrix - Test Set:")
evaluate_model(model, test_loader, device, class_names)


# =========================================================================
# 6. Confusion Matrix (Training e Test Set) - Calcolo, Plot e Salvataggio
# =========================================================================
class_names = ['Class_0', 'Class_1', 'Class_2', 'Class_3', 'Class_4', 'Class_5']
model.eval()

# ----------------- 6.1 TRAINING SET -----------------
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
plt.title('Confusion Matrix - PCA Pruned (Training Set)', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Predicted Labels', fontsize=11)
plt.ylabel('True Labels', fontsize=11)
plt.tight_layout()

cm_train_path = os.path.join(log_folder, f"confusion_matrix_train_PCA_PRUNED_{session_id}.png")
plt.savefig(cm_train_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"--- Matrice di Confusione Train salvata in: {cm_train_path} ---")

print("\nClassification Report - Training Set:")
evaluate_model(model, train_loader, device, class_names)


# ----------------- 6.2 TEST SET -----------------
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
plt.title('Confusion Matrix - PCA Pruned (Test Set)', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Predicted Labels', fontsize=11)
plt.ylabel('True Labels', fontsize=11)
plt.tight_layout()

cm_test_path = os.path.join(log_folder, f"confusion_matrix_test_PCA_PRUNED_{session_id}.png")
plt.savefig(cm_test_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"--- Matrice di Confusione Test salvata in: {cm_test_path} ---")

print("\nClassification Report - Test Set:")
evaluate_model(model, test_loader, device, class_names)



"""

print(f"Inizio training modello Quantizzato + PCA Pruned...")
for epoch in range(50): # Imposta le epoche che desideri
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

# 6. Valutazione Finale
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()

        
print(f"Accuratezza Modello Quantizzato + PCA Pruned: {100 * correct / total:.2f}%")

"""