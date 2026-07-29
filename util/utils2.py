import pandas as pd
import numpy as np
import torch
from torch import nn
import math
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
import glob
from sklearn.model_selection import train_test_split

def estimate_model_memory(model,
                          fixed_point_bits=8,
                          binary_bits=1,
                          bias_bits=16,
                          bn_param_bits=16,
                          verbose=True):

    total_bytes = 0
    layer_details = []

    for name, module in model.named_modules():

        layer_bytes = 0

        # -----------------------------
        # Linear (32-bit weights)
        # -----------------------------
        if module.__class__.__name__ == "Linear":

            weight = module.weight
            n_params = weight.numel()

            weight_bytes = math.ceil(n_params * 32 / 8)
            layer_bytes += weight_bytes

            if module.bias is not None:
                bias_bytes = math.ceil(module.bias.numel() * 32 / 8)
                layer_bytes += bias_bytes
                
        # -----------------------------
        # Brevitas QuantLinear (Quantized weights)
        # -----------------------------
        elif module.__class__.__name__ == "QuantLinear":

            weight = module.weight
            n_params = weight.numel()

            # Usiamo il parametro fixed_point_bits della funzione (es. 8)
            weight_bytes = math.ceil(n_params * fixed_point_bits / 8)
            layer_bytes += weight_bytes

            if hasattr(module, 'bias') and module.bias is not None:
                # Per i bias usiamo il parametro bias_bits (es. 16)
                bias_bytes = math.ceil(module.bias.numel() * bias_bits / 8)
                layer_bytes += bias_bytes
        # -----------------------------
        # FixedPointDense (8-bit weights)
        # -----------------------------
#        if module.__class__.__name__ == "FixedPointDense":

#            weight = module.weight
#            n_params = weight.numel()

#            weight_bytes = math.ceil(n_params * fixed_point_bits / 8)
#            layer_bytes += weight_bytes

#            if module.bias is not None:
#                bias_bytes = math.ceil(module.bias.numel() * bias_bits / 8)
#                layer_bytes += bias_bytes

        # -----------------------------
        # BinaryLinear (1-bit weights)
        # -----------------------------
#        elif module.__class__.__name__ == "BinaryLinear":

#            weight = module.weight
#            n_params = weight.numel()

#            weight_bytes = math.ceil(n_params * binary_bits / 8)
#            layer_bytes += weight_bytes

#            if module.bias is not None:
#                bias_bytes = math.ceil(module.bias.numel() * bias_bits / 8)
#                layer_bytes += bias_bytes

        # -----------------------------
        # BatchNorm1d
        # -----------------------------
        elif isinstance(module, nn.BatchNorm1d):

            n = module.num_features

            # gamma + beta + running_mean + running_var
            total_bn_params = 4 * n

            bn_bytes = math.ceil(total_bn_params * bn_param_bits / 8)
            layer_bytes += bn_bytes

        if layer_bytes > 0:
            total_bytes += layer_bytes
            layer_details.append((name, layer_bytes))

    if verbose:
        print("==== Per-layer memory estimation (chip format) ====")
        for name, b in layer_details:
            print(f"{name:20s}: {b:6d} bytes")

        print("---------------------------------------------------")
        print(f"TOTAL: {total_bytes} bytes")
        print("---------------------------------------------------")

    return total_bytes

def load_air_dataset(path_to_air_dataset) :
    train_df = pd.read_csv(path_to_air_dataset + 'dataset_air_train.csv')
    test_df = pd.read_csv(path_to_air_dataset + 'dataset_air_test.csv')

    x_train = train_df.iloc[:, :-1].values.astype('float32')
    x_test = test_df.iloc[:, :-1].values.astype('float32')

    categories = train_df.iloc[:, -1].unique()

    y_train_series = pd.Categorical(train_df.iloc[:, -1], categories=categories)
    y_test_series = pd.Categorical(test_df.iloc[:, -1], categories=categories)

    y_train = y_train_series.codes.astype('int32')
    y_test = y_test_series.codes.astype('int32')

    num_classes = len(categories)

    x_train = np.delete(x_train, [-3, -4], axis=1)
    x_test = np.delete(x_test, [-3, -4], axis=1)
    return x_train, y_train, x_test, y_test, num_classes


def evaluate_model(model, test_loader, device, class_names):
    """
    Evaluates the model, prints per-class accuracy and plots the confusion matrix.
    
    Args:
        model: Trained PyTorch model
        test_loader: DataLoader for test data
        device: 'cuda' or 'cpu'
        class_names: List of strings containing class names (e.g., ['cat', 'dog', 'bird'])
    """
    
    model.eval()  # Set the model to evaluation mode
    
    y_true = []
    y_pred = []

    # Disable gradient calculation for efficiency
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            
            # Get the predicted class (index with highest score)
            _, preds = torch.max(outputs, 1)
            
            # Append results to lists (move to CPU and convert to numpy)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # Convert lists to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # --- 1. Confusion Matrix ---
    cm = confusion_matrix(y_true, y_pred)
    
    # --- 2. Per-Class Accuracy ---
    # Classification report gives precision, recall, f1-score per class
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Alternatively, calculate per-class accuracy manually from the confusion matrix
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    print("-" * 30)
    print("Per-Class Accuracy Breakdown:")
    for i, acc in enumerate(per_class_acc):
        print(f"Class '{class_names[i]}': {acc * 100:.2f}%")
    print("-" * 30)

    # --- 3. Plotting the Confusion Matrix ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.show()

    return cm



def estimate_model_memory_quant(model, fixed_point_bits=8, bias_bits=16, verbose=True):
    total_w, total_b = 0, 0
    print(f"\n{'Layer':15s} | {'Pesi (8-bit)':>12s} | {'Bias (16-bit)':>13s}")
    print("-" * 50)
    for name, module in model.named_modules():
        if module.__class__.__name__ == "QuantLinear":
            w_bytes = math.ceil(module.weight.numel() * fixed_point_bits / 8)
            b_bytes = math.ceil(module.bias.numel() * bias_bits / 8) if module.bias is not None else 0
            total_w += w_bytes
            total_b += b_bytes
            print(f"{name:15s} | {w_bytes:10d} bytes | {b_bytes:10d} bytes")
    
    print("-" * 50)
    print(f"TOTALE PESI: {total_w} B | TOTALE BIAS: {total_b} B")
    print(f"FOOTPRINT TOTALE: {total_w + total_b} bytes ({ (total_w + total_b)/1024:.2f} KB)\n")


#funzioni per water dataset

def process_water_subdirectory(dir_path, output_name, root_water_dir):
    """
    Funzione di utilità interna: scansiona una cartella specifica (es. Training),
    estrae le feature EIS, mappa le etichette testuali e salva un file .npy.
    """
    processed_dir = os.path.join(root_water_dir, "processed_npy")
    os.makedirs(processed_dir, exist_ok=True)
    
    npy_x_path = os.path.join(processed_dir, f"x_{output_name}.npy")
    npy_y_path = os.path.join(processed_dir, f"y_{output_name}.npy")
    mapping_path = os.path.join(processed_dir, "label_mapping.npy")

    # Se il file .npy specifico esiste già, lo carichiamo all'istante
    if os.path.exists(npy_x_path) and os.path.exists(npy_y_path):
        print(f"[TEST] File pre-elaborati trovati per {output_name}. Caricamento rapido...")
        X = np.load(npy_x_path)
        Y = np.load(npy_y_path)
        label_to_idx = np.load(mapping_path, allow_pickle=True).item()
        return X, Y, label_to_idx

    # Altrimenti, facciamo la scansione ricorsiva dei .csv nella cartella indicata
    print(f"[TEST] Elaborazione dei file CSV in corso per la cartella: {dir_path} ...")
    search_path = os.path.join(dir_path, "**", "*.csv")
    csv_files = glob.glob(search_path, recursive=True)
    
    if len(csv_files) == 0:
        raise FileNotFoundError(f"Nessun file CSV trovato in {dir_path}.")

    all_features = []
    all_labels_text = []
    
    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path, sep=';')
            # 10 colonne di feature EIS (fase e quadratura degli elettrodi)
            features = df.iloc[:, :10].values.astype(np.float32)
            labels = df.iloc[:, 10].values # Undicesima colonna = LABEL string
            
            all_features.append(features)
            all_labels_text.extend(labels)
        except Exception as e:
            print(f"[ATTENZIONE] Errore nel file {os.path.basename(file_path)}: {e}")
            continue

    X = np.vstack(all_features)
    all_labels_text = np.array(all_labels_text)
    
    unique_labels = np.unique(all_labels_text)
    
    # Gestione dinamica coerente del mapping tra train e test
    if os.path.exists(mapping_path):
        label_to_idx = np.load(mapping_path, allow_pickle=True).item()
        for label in unique_labels:
            if label not in label_to_idx:
                label_to_idx[label] = len(label_to_idx)
    else:
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    
    Y = np.array([label_to_idx[l] for l in all_labels_text], dtype=np.int64)
    
    np.save(npy_x_path, X)
    np.save(npy_y_path, Y)
    np.save(mapping_path, label_to_idx)
    
    print(f"[TEST] Cartella {output_name} salvata con successo. Matrice shape: {X.shape}")
    return X, Y, label_to_idx


def load_water_dataset(root_water_dir):
    """
    Carica i dati mantenendo la separazione fisica originale di SensiChips.
    """
    subdirs = os.listdir(root_water_dir)
    train_dir = None
    test_dir = None
    
    for sd in subdirs:
        full_p = os.path.join(root_water_dir, sd)
        if os.path.isdir(full_p):
            if "train" in sd.lower():
                train_dir = full_p
            elif "test" in sd.lower():
                test_dir = full_p

    if not train_dir or not test_dir:
        raise FileNotFoundError("Impossibile trovare le sottocartelle di 'Training' e 'Test' nel percorso indicato.")

    x_train, y_train, label_mapping = process_water_subdirectory(train_dir, "train", root_water_dir)
    x_test, y_test, _ = process_water_subdirectory(test_dir, "test", root_water_dir)
    
    num_classes = len(label_mapping)
    
    print("\nMappatura finale delle Sostanze (Condivisa Train/Test):")
    for label, idx in sorted(label_mapping.items(), key=lambda item: item[1]):
        print(f"  -> Classe {idx:02d}: {label}")
    print("============================================================\n")

    return x_train, y_train, x_test, y_test, num_classes
