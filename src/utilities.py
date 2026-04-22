from rdkit import Chem
import copy
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

def get_unique_atoms(smiles_list):
    unique_atoms = dict()
    for smiles in smiles_list:
        if smiles is None:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            for atom in mol.GetAtoms():
                unique_atoms[atom.GetSymbol()] = unique_atoms.get(atom.GetSymbol(), 0) + 1
    return unique_atoms


def plot_training_history(history, plot_metrics=False, save_path=None, show_plot=True):
    

    epochs = range(1, len(history["train_loss"]) + 1)

    if not plot_metrics:
        fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
        ax.plot(epochs, history["train_loss"], label="Train Loss")
        ax.plot(epochs, history["val_loss"], label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training and Validation Loss")
        ax.legend()
        ax.grid()
    else:
        num_metrics = len([key for key in history.keys() if key.startswith("train_")])
        fig, axes = plt.subplots(
            nrows= num_metrics, 
            ncols= 1, 
            figsize=(4, 6 * num_metrics),
            layout="constrained"
        )
        axes = axes.flatten() if num_metrics > 1 else [axes]

        # Plot metrics
        for i, key in enumerate([key for key in history.keys() if key.startswith("train_")]):

            axes[i].plot(epochs, history[key], label=f"Train {key.split('_')[1]}")
            axes[i].plot(epochs, history[f"val_{key.split('_')[1]}"], label=f"Val {key.split('_')[1]}")
            axes[i].set_xlabel("Epoch")
            axes[i].set_ylabel(key.split('_')[1])
            axes[i].set_title(f"Training and Validation {key.split('_')[1]}")
            axes[i].legend()
            axes[i].grid(True)

    if save_path:
        plt.savefig(save_path)
        
    if show_plot:
        plt.show()

