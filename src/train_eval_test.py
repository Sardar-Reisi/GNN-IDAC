import torch
import copy
from tqdm.auto import tqdm
import time
from datetime import timedelta

def train_step(
    model: torch.nn.Module,
    dataloaders: list[torch.utils.data.DataLoader],
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device = torch.device("cpu"),
):
    """
    A single training step (epoch)
    Args:
        model: The GNN model to train
        dataloaders: List of DataLoaders [solute_loader, solvent_loader] providing batches of graph data
        loss_fn: Loss function (e.g., MSELoss)
        optimizer: Optimizer (e.g., Adam)
        metrics: Dictionary of metrics to track during training (e.g., {"mae": mean_absolute_error})
    Returns:
        Average loss over the epoch
    """
    model.train()
    model.to(device)
    loss_fn.to(device)
    total_loss = 0.0
    
    # Epoch loop over batches
    for solute_batch, solvent_batch in zip(dataloaders[0], dataloaders[1]):
        solute_batch = solute_batch.to(device)
        solvent_batch = solvent_batch.to(device)

        target = solvent_batch.y[:, 0].unsqueeze(1).to(device)  # ln_IDAC_exp

        # Forward pass
        outputs, _ = model(solvent=solvent_batch, solute=solute_batch)
        loss = loss_fn(outputs, target)
        total_loss += loss.item()

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Average loss over the epoch
    avg_loss = total_loss / len(dataloaders[0])

    return avg_loss

@torch.no_grad()
def val_step(
    model: torch.nn.Module,
    dataloaders: list[torch.utils.data.DataLoader],
    loss_fn: torch.nn.Module,
    device: torch.device = torch.device("cpu"),
):
    """
    A single validation step (epoch)
    Args:
        model: The GNN model to evaluate
        dataloaders: List of DataLoaders [solute_loader, solvent_loader] providing batches of graph data
        loss_fn: Loss function (e.g., MSELoss)

    Returns:
        Average loss and metrics over the epoch
    """
    model.eval()
    model.to(device)
    loss_fn.to(device)
    total_loss = 0.0

    for solute_batch, solvent_batch in zip(dataloaders[0], dataloaders[1]):
        solute_batch = solute_batch.to(device)
        solvent_batch = solvent_batch.to(device)

        target = solvent_batch.y[:, 0].unsqueeze(1).to(device)  # ln_IDAC_exp

        # Forward pass
        outputs, _ = model(solvent=solvent_batch, solute=solute_batch)
        loss = loss_fn(outputs, target)
        total_loss += loss.item()

    # Average loss over the epoch
    avg_loss = total_loss / len(dataloaders[0])

    return avg_loss


def train_model(
    model: torch.nn.Module,
    train_loaders: list[torch.utils.data.DataLoader],
    val_loaders: list[torch.utils.data.DataLoader],
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler = None,
    device: torch.device = torch.device("cpu"),
    epochs: int = 100,
    early_stopping_patience: int = 10,
    verbose: bool = True,
):
    """
    Train the GNN model for a specified number of epochs
    Args:
        model: The GNN model to train
        train_loaders: List of DataLoaders [solute_loader, solvent_loader] for training data
        val_loaders: List of DataLoaders [solute_loader, solvent_loader] for validation data
        loss_fn: Loss function (e.g., MSELoss)
        optimizer: Optimizer (e.g., Adam)
        device: Device to run the training on (e.g., "cpu" or "cuda")
        epochs: Number of epochs to train
        early_stopping_patience: Number of epochs to wait before early stopping
        verbose: Whether to print training progress
    Returns:
        A history dictionary containing training and validation losses and metrics
    """
    history = {
        "train_loss": [],
        "val_loss": [],
    }

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = -1
    stale_epochs = 0

    model.to(device)
    loss_fn.to(device)
    start_time = time.perf_counter()
    for epoch in tqdm(range(epochs), desc="Training Epochs", disable=not verbose):
        # Train and validate for one epoch
        train_loss = train_step(model, train_loaders, loss_fn, optimizer, device)
        val_loss = val_step(model, val_loaders, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # Update learning rate if scheduler is provided
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Print epoch summary
        if verbose:
            tqdm.write(
                f"Epoch {epoch+1: >4}/{epochs: <4} | " + 
                f"Train Loss: {train_loss:<10.4f} | " + 
                f"Val Loss: {val_loss:<10.4f} |"
            )

        # Check for improvement
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        
        if epoch > early_stopping_patience and history["val_loss"][-1] > max(history["val_loss"][-early_stopping_patience:]):
            if verbose:
                tqdm.write(f"Early stopping at epoch {epoch+1} due to no improvement in validation loss.")
            break
    end_time = time.perf_counter()
    model.load_state_dict(best_state)

    history["best_epoch"] = best_epoch
    history["best_validation_loss"] = best_val
    history["best_state"] = best_state
    history["training_time"] = str(timedelta(seconds=int(end_time - start_time)))
    return history 

@torch.no_grad()
def test_model(
    model: torch.nn.Module,
    dataloaders: list[torch.utils.data.DataLoader],
    metrics: dict = None,
    device: torch.device = torch.device("cpu"),
):
    """
    Test the GNN model on a given dataloader
    Args:
        model: The GNN model to test
        dataloaders: List of DataLoaders providing batches of graph data
        metrics: Dictionary of metrics to compute during testing (e.g., {"mae": mean_absolute_error})
        device: Device to run the testing on (e.g., "cpu" or "cuda")
    Returns:
        A dictionary containing computed metrics over the test set
    """
    model.eval()
    model.to(device)
    all_outputs = []
    all_targets = []

    for solute_batch, solvent_batch in zip(dataloaders[0], dataloaders[1]):
        solute_batch = solute_batch.to(device)
        solvent_batch = solvent_batch.to(device)

        y = solvent_batch.y[:, 0].unsqueeze(1).to(device)  # ln_IDAC_exp

        # Forward pass
        outputs, _ = model(solvent=solvent_batch, solute=solute_batch)
        all_outputs.append(outputs.cpu())
        all_targets.append(y.cpu())

    all_outputs = torch.cat(all_outputs, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    
    if metrics is not None:
        metric_values = {k: v(all_targets, all_outputs) for k, v in metrics.items()}
    else:
            metric_values = None

    return all_targets, all_outputs, metric_values