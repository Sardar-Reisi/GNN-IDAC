# test_model.py
# --------------------------
import sys

EXPERIMENT_ID = sys.argv[1] if len(sys.argv) > 1 else '01'
# --------------------------

import pickle
import json
import torch

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Setup project path to enable imports from src
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.resolve()))

from src.train_eval_test import test_model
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

# Model path
model_path = Path(f'./experiments/{EXPERIMENT_ID}/{EXPERIMENT_ID}_gnn_idac.pth')

# Metrics
metrics = {
    "mae": mean_absolute_error,
    "mse": mean_squared_error,
    "r2": r2_score,
}

if __name__ == "__main__":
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

    ## Test Solute and Solvent dataloaders
    with open(dataloaders_dir / 'test_loader_solute.pkl', 'rb') as f:
        test_loader_solute = pickle.load(f)
    with open(dataloaders_dir / 'test_loader_solvent.pkl', 'rb') as f:
        test_loader_solvent = pickle.load(f)
    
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
    gnn_model.load_state_dict(torch.load(model_path))     # Load the state dict

    # Test the model
    train_targets, train_predicts, train_metrics = test_model(model=gnn_model, dataloaders=[train_loader_solute, train_loader_solvent], metrics=metrics)
    val_targets, val_predicts, val_metrics = test_model(model=gnn_model, dataloaders=[val_loader_solute, val_loader_solvent], metrics=metrics)
    test_targets, test_predicts, test_metrics = test_model(model=gnn_model, dataloaders=[test_loader_solute, test_loader_solvent], metrics=metrics)

    # save the metrics to a json file
    metrics_dict = {
        "experiment_id": EXPERIMENT_ID,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics
    }
    metrics_dir = Path(f'./experiments/{EXPERIMENT_ID}')
    with open(metrics_dir / f'{EXPERIMENT_ID}_metrics.json', 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    
    # Plot the parity plots

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.scatter(train_targets, train_predicts, alpha=0.4, color='skyblue', marker='o', label='Train', s=100)
    ax.scatter(val_targets, val_predicts, alpha=0.5, color='orange', marker='s', label='Val', s=50)
    ax.scatter(test_targets, test_predicts, alpha=0.9, color='green', marker='^', label='Test', s=30)
    ax.plot([train_targets.min(), train_targets.max()], [train_targets.min(), train_targets.max()], 'r--', label='Ideal')
    ax.set_xlabel(r"True ln(\gamma^inf)")
    ax.set_ylabel(r"Predicted ln(\gamma^inf)")
    ax.set_title(f"Parity Plot for Iinfinity Activity Coefficients")
    ax.legend()
    ax.grid()

    plt.savefig(f'./experiments/{EXPERIMENT_ID}/plots/{EXPERIMENT_ID}_parity_plot.png')
    
    print(f"Test Complete!")
    print(f"Metrics saved to {metrics_dir}/{EXPERIMENT_ID}_metrics.json")
    print(f"Parity plots saved to {metrics_dir}/plots/{EXPERIMENT_ID}_parity_plot.png")