"""
PocketNN-like Integer-Only Neural Network - PRONTO PER TESI
============================================================
Confronto con Brevitas (912 bytes) tramite:
- Integrazione SMOTE (Training bilanciato)
- Dataset Air Reale + Scaler standardizzato
- Generazione automatica Grafici (Confusion Matrix & Learning Curve)
- Sistema di Logging automatico su file di testo (.log)
- Calcolo Footprint di Memoria reale (INT8)
"""

import os
import sys
import numpy as np
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from utils2 import *
from logger_utils import *

# ============================================================
# 0. SETUP CARTELLE LOG E LOGGER DUPLEX
# ============================================================
session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M") + "_PocketNN"
log_file = start_logging(prefix=f"PocketNN_{session_id}")
log_folder = "../logs/pocketnn_experiment"
os.makedirs(log_folder, exist_ok=True)


class LoggerDuplex(object):
    """Sdoppia il flusso di print: scrive contemporaneamente a video e su file log"""
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

#sys.stdout = LoggerDuplex(log_file_path)

print("============================================================")
print("             START POCKETNN SIMULATION LOG                  ")
print("============================================================")

# ============================================================
# 1. CARICAMENTO DATASET REALE E PREPROCESSING
# ============================================================
print("Caricamento dataset in corso...")
x_train_np, y_train_np, x_test_np, y_test_np, num_classes = load_air_dataset('../dataset_air_14/')

scaler = StandardScaler()
x_train_np = scaler.fit_transform(x_train_np).astype(np.float32)
x_test_np = scaler.transform(x_test_np).astype(np.float32)

# Clipping standardizzato per l'ingresso quantizzato
x_train_np = np.clip(x_train_np, -1, 1)
x_test_np = np.clip(x_test_np, -1, 1)

# ============================================================
# 2. APPLICAZIONE SMOTE (Indispensabile per il confronto)
# ============================================================
print(f"Distribuzione pre-SMOTE: {np.bincount(y_train_np)}")
smote = SMOTE(random_state=42)
x_train_resampled, y_train_resampled = smote.fit_resample(x_train_np, y_train_np)
print(f"Distribuzione post-SMOTE: {np.bincount(y_train_resampled)}")

def saturate(x):
    return np.clip(x, -127, 127).astype(np.int8)

# ============================================================
# 3. DEFINIZIONE LAYER E RETE INTEGER-ONLY
# ============================================================
class IntegerLayer:
    def __init__(self, in_features, out_features):
        self.W = np.random.randint(-127, 127, (in_features, out_features), dtype=np.int8)
        self.b = np.zeros(out_features, dtype=np.int32)
        
    def forward(self, x):
        return np.dot(x.astype(np.int32), self.W.astype(np.int32)) + self.b

class PocketMLP:
    def __init__(self, input_dim, num_classes):
        self.fc1 = IntegerLayer(input_dim, 15)
        self.fc2 = IntegerLayer(15, 30)
        self.fc3 = IntegerLayer(30, num_classes)

    def forward(self, x):
        x_q = (x * 127).astype(np.int8)
        h1 = self.fc1.forward(x_q)
        h1 = np.maximum(0, h1) >> 7
        
        h2 = self.fc2.forward(h1.astype(np.int8))
        h2 = np.maximum(0, h2) >> 7
        
        out = self.fc3.forward(h2.astype(np.int8))
        return out, h1, h2

    def train_step(self, x, target):
        out, h1, h2 = self.forward(x)
        target_vec = np.zeros(out.shape[-1], dtype=np.int16)
        target_vec[target] = 127
        
        out = np.clip(out, -127, 127)
        error = out.astype(np.int16) - target_vec

        # Output Layer backprop
        grad3 = np.outer(h2.astype(np.int16), error)
        self.fc3.W = saturate(self.fc3.W.astype(np.int16) - (grad3 // 32))
        
        # Hidden Layer 2 backprop
        hidden2 = error @ self.fc3.W.T
        grad2 = np.outer(h1.astype(np.int16), hidden2)
        self.fc2.W = saturate(self.fc2.W.astype(np.int16) - (grad2 // 32))

        # Hidden Layer 1 backprop
        hidden1 = hidden2 @ self.fc2.W.T
        x_q = (x * 127).astype(np.int8)
        grad1 = np.outer(x_q.astype(np.int16), hidden1)
        self.fc1.W = saturate(self.fc1.W.astype(np.int16) - (grad1 // 32))

        return np.mean(np.abs(error))

# ============================================================
# 4. ADDESTRAMENTO ED ESTRAZIONE LEARNING CURVE
# ============================================================
model = PocketMLP(x_train_np.shape[1], num_classes)
epochs = 300
loss_history = []

print("\nInizio Addestramento...")
for epoch in range(epochs):
    total_loss = 0
    # Mescola gli indici della distribuzione riscalata con SMOTE
    indices = np.random.permutation(len(x_train_resampled))
    x_shuffled = x_train_resampled[indices]
    y_shuffled = y_train_resampled[indices]

    for i in range(len(x_shuffled)):
        loss = model.train_step(x_shuffled[i], y_shuffled[i])
        total_loss += loss

    avg_loss = total_loss / len(x_train_resampled)
    loss_history.append(avg_loss)

    if epoch % 10 == 0:
        print(f"Epoch {epoch:03d}/{epochs} -> Loss Media L1: {avg_loss:.4f}")

# Generazione Grafico della Learning Curve
plt.figure(figsize=(8, 5))
plt.plot(range(epochs), loss_history, color='teal', linewidth=2, label='Training Loss (Integer L1)')
plt.title('Learning Curve - PocketNN Integer Training')
plt.xlabel('Epochs')
plt.ylabel('Mean Absolute Error')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
learning_curve_path = os.path.join(log_folder, f"pocketnn_learning_curve_{session_id}.png")
plt.savefig(learning_curve_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\n[GRAFICO] Learning curve salvata in: {learning_curve_path}")

# ============================================================
# 5. INFERENZA, CLASSIFICATION REPORT E CONFUSION MATRIX PLOT
# ============================================================
print("\nEsecuzione inferenza sul Test Set...")
raw_outputs, _, _ = model.forward(x_test_np)
predictions = np.argmax(raw_outputs, axis=1)

accuracy = np.mean(predictions == y_test_np)
print(f"\nAccuratezza Totale PocketNN-like: {accuracy * 100:.2f}%")

print("\n--- DETAILED CLASSIFICATION REPORT ---")
report = classification_report(y_test_np, predictions, target_names=[f"Class_{i}" for i in range(num_classes)])
print(report)

# Calcolo e visualizzazione grafica (Plot) della matrice di confusione
cm = confusion_matrix(y_test_np, predictions)
print("Confusion Matrix (Valori testuali):")
print(cm)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=[f"Class_{i}" for i in range(num_classes)],
            yticklabels=[f"Class_{i}" for i in range(num_classes)])
plt.title('Confusion Matrix - PocketNN Integer-Only Inference', fontsize=14)
plt.xlabel('Predicted Labels', fontsize=12)
plt.ylabel('True Labels', fontsize=12)
conf_matrix_path = os.path.join(log_folder, f"pocketnn_confusion_matrix_{session_id}.png")
plt.savefig(conf_matrix_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[GRAFICO] Matrice di confusione salvata in: {conf_matrix_path}")

# ============================================================
# 6. ANALISI COMPLETA DELLA MEMORIA (FOOTPRINT)
# ============================================================
total_weights = (model.fc1.W.size + model.fc2.W.size + model.fc3.W.size)
total_biases = (model.fc1.b.size + model.fc2.b.size + model.fc3.b.size)

weight_mem = total_weights * 1   # INT8 = 1 Byte
bias_mem = total_biases * 4     # INT32 = 4 Byte
total_mem = weight_mem + bias_mem

print("\n============================================================")
print("                 ANALISI MEMORIA (FOOTPRINT)                ")
print("============================================================")
print(f"Pesi totali nello spazio di calcolo: {total_weights} elementi")
print(f"Bias totali nello spazio di calcolo: {total_biases} elementi")
print(f"-> Allocazione di memoria Pesi (INT8):   {weight_mem} bytes")
print(f"-> Allocazione di memoria Bias (INT32):  {bias_mem} bytes")
print(f"--> MEMORIA TOTALE OCCUPATA DAL MODELLO: {total_mem} bytes")
print(f"--> Delta vs Brevitas (vincolo 912B):     {total_mem - 912} bytes")
print("============================================================")

# Ripristina l'uscita standard corretta e chiude il file log
sys.stdout = sys.stdout.terminal
print(f"\n[LOG] Script completato con successo. Registro salvato in: {log_file_path}")