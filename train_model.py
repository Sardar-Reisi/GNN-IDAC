# train_model.py
# --------------------------------------

import sys
from pathlib import Path

# Setup project path to enable imports from src
sys.path.insert(0, str(Path(__file__).parent.parent.parent.resolve()))

import json
import pickle

import torch
from torch import nn

from src.train_eval_test import train_model
from src.utilities import plot_training_history
from src.GNN_architectures import GNN_IDAC

# Load configuration from config.json
EXPERIMENT_ID = sys.argv[1] if len(sys.argv) > 1 else '01'
config_path = Path('./experiments/00_configs') / f"{EXPERIMENT_ID}_config.json"
with open(config_path, "r") as f:
    config = json.load(f)
 
# Extract configuration values
## GNN hyperparameters
NUM_LAYER = config["model"]["gnn"]["num_layer"]
DROP_RATIO = config["model"]["gnn"]["drop_ratio"]
CONV_DIM = config["model"]["gnn"]["conv_dim"]
GNN_TYPE = config["model"]["gnn"]["gnn_type"]
JK = config["model"]["gnn"]["jk"]
GRAPH_POOLING = config["model"]["gnn"]["graph_pooling"]
NEURON_MESSAGE = config["model"]["gnn"]["neurons_message"]

## MLP hyperparameters
MLP_DIMS = config["model"]["mlp"]["dims"]
MLP_LAYERS = len(MLP_DIMS)

## Training hyperparameters
EPOCHS = config["training"]["epochs"]
EARLY_STOPPING_PATIENCE = config["training"]["early_stopping_patience"]
LR = config["training"]["learning_rate"]
WEIGHT_DECAY = config["training"]["weight_decay"]

# dataloaders directory
dataloaders_dir = Path('./data/dataloaders')


if __name__ == "__main__":
    # Create experiment directory if it doesn't exist
    experiment_dir = Path(f'./experiments/{EXPERIMENT_ID}')
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Create plots directory
    plots_dir = Path(f'./experiments/{EXPERIMENT_ID}/plots/')
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # load the dataloaders
    ## Train Solute and Solvent dataloaders
    with open(dataloaders_dir / 'train_loader_solute.pkl', 'rb') as f:
        train_loader_solute = pickle.load(f)
    with open(dataloaders_dir / 'train_loader_solvent.pkl', 'rb') as f:
        train_loader_solvent = pickle.load(f)

    ## Val Solute and Solvent dataloaders
    with open(dataloaders_dir / 'val_loader_solute.pkl', 'rb') as f:
        val_loader_solute = pickle.load(f)
    with open(dataloaders_dir / 'val_loader_solvent.pkl', 'rb') as f:
        val_loader_solvent = pickle.load(f)

    # Model initialization
    gnn_model = GNN_IDAC(
        num_layer=NUM_LAYER,
        drop_ratio=DROP_RATIO,
        conv_dim=CONV_DIM,
        gnn_type=GNN_TYPE,
        JK=JK,
        graph_pooling=GRAPH_POOLING,
        neurons_message=NEURON_MESSAGE,
        mlp_layers=MLP_LAYERS,
        mlp_dims=MLP_DIMS
    )

    # Training setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("-" * 50)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(gnn_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, mode='min', factor=0.5, patience=5)

    # Train the model
    history = train_model(
        model=gnn_model,
        train_loaders=[train_loader_solute, train_loader_solvent],
        val_loaders=[val_loader_solute, val_loader_solvent],
        loss_fn=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=EPOCHS,
        device=device,
        verbose=True,
        early_stopping_patience=EARLY_STOPPING_PATIENCE
    )

    # Save the best model (from epoch with lowest validation loss)
    # Load the best model state before saving
    gnn_model.load_state_dict(history['best_state'])
    with open(f'./experiments/{EXPERIMENT_ID}/{EXPERIMENT_ID}_gnn_idac.pth', 'wb') as f:
        torch.save(gnn_model.state_dict(), f)

    # Save training history    
    with open(f'./experiments/{EXPERIMENT_ID}/{EXPERIMENT_ID}_training_history.pkl', 'wb') as f:
        pickle.dump(history, f)
    
    # Plot the training history
    plot_training_history(history, save_path=f'./experiments/{EXPERIMENT_ID}/plots/{EXPERIMENT_ID}_training_history.png', show_plot=False)

    # Print training summary
    print("-" * 50)
    print("Training completed!")
    print(f"Training Time: {history['training_time']}")
    print(f"Best Validation Loss: {history['best_validation_loss']:.4f} at epoch {history['best_epoch']}")
    print(f"Model saved to ./experiments/{EXPERIMENT_ID}/{EXPERIMENT_ID}_gnn_idac.pth")
    print(f"Training history saved to ./experiments/{EXPERIMENT_ID}/{EXPERIMENT_ID}_training_history.pkl")