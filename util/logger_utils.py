import sys
import datetime
import os
import matplotlib.pyplot as plt


class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        # Necessario per la gestione del buffer in VS Code e terminali vari
        self.terminal.flush()
        self.log.flush()

def start_logging(prefix="esecuzione",session_id=None):
    """Inizializza il logging su file con timestamp."""
    # Crea cartella 'logs' se non esiste per tenere pulito il workspace
    if not os.path.exists('logs'):
        os.makedirs('logs')
    
# Usiamo una variabile locale di supporto per evitare conflitti di nome
    final_session_id = session_id 
    
    if final_session_id is None:
        final_session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    
    filename = f"../logs/{prefix}_{final_session_id}.txt"
    
    sys.stdout = Logger(filename)
    print(f"--- Sessione avviata: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
    print(f"--- ID Sessione: {final_session_id} ---")
    
    return final_session_id # Restituiamo l'ID così il file principale può usarlo



def save_learning_curves(history, session_id, prefix="MLP"):
    """
    Genera e salva un grafico con l'andamento di Loss e Accuracy.
    """
    # Creiamo una figura con due sottografici (uno sopra l'altro)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Grafico della Loss
    ax1.plot(history['train_loss'], color='tab:red', label='Training Loss')
    ax1.set_title(f'Convergenza Modello - ID: {session_id}')
    ax1.set_xlabel('Epoche')
    ax1.set_ylabel('Loss')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # Grafico dell'Accuratezza
    ax2.plot(history['train_acc'], color='tab:blue', linestyle='--', label='Train Accuracy')
    ax2.plot(history['test_acc'], color='tab:green', label='Test Accuracy')
    ax2.set_xlabel('Epoche')
    ax2.set_ylabel('Accuratezza (%)')
    ax2.set_ylim([0, 100]) # Fissiamo il range 0-100 per chiarezza
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    
    # Salvataggio
    if not os.path.exists('plots'):
        os.makedirs('plots')
        
    plot_filename = f"plots/curve_{prefix}_{session_id}.png"
    plt.savefig(plot_filename)
    plt.close() # Chiude la figura per liberare memoria
    print(f"--- Grafico di convergenza salvato in: {plot_filename} ---")        
