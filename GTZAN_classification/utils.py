from torch.utils.data import DataLoader
import torch
from torch import nn
import time
import copy


def make_loaders(train_subset, validation_subset, test_subset, batch_size=100):
    """Return train_loader, validation_loader, test_loader. Shuffle only the training loader."""
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)
    
    return train_loader, validation_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, loss_function, device):
    """Return mean cross-entropy loss and genre accuracy for a supplied loader."""
    model = model.to(device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device=device, dtype=torch.long)

        logits = model.forward_logits(images)
        loss = loss_function(logits, labels)
        predictions = logits.argmax(dim=1)

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
        
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy


def train(model, train_loader, validation_loader, max_epochs=100, patience=6, min_delta=1e-4, device="cpu"):
    """Train on `train_loader` and select a checkpoint using validation loss."""

    # Measure wall-clock time, including setup, validation, and checkpoint restoration.
    device = torch.device(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
        
    start_time = time.perf_counter()

    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Move the model to the device and create cross-entropy loss plus Adam.
    model = model.to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    #initialise training-loss, validation-loss, and validation-accuracy
    #histories, plus best-state, best-epoch, and stale-epoch trackers.
    train_losses = []
    val_losses = []
    val_accuracies = []

    best_val_loss = float('inf')
    best_val_accuracy = 0.0
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    stopping_epoch = 0

    for epoch in range(max_epochs):
        model.train()

        total_train_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device=device, dtype=torch.long)

            optimizer.zero_grad()

            logits = model.forward_logits(images)
            loss = loss_function(logits, labels)

            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            total_train_loss += loss.item() * batch_size
            total_samples += batch_size

        avg_train_loss = total_train_loss / total_samples
        train_losses.append(avg_train_loss)

        #after each epoch, call `evaluate()` on `validation_loader` and
        #append all requested values; print validation loss and accuracy.
        val_loss, val_accuracy = evaluate(
            model, validation_loader, loss_function, device
        )

        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        stopping_epoch = epoch + 1

        print(
            f"Epoch {epoch + 1}/{max_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

        #deep-copy any state improving validation loss by `min_delta` and
        #stop after `patience` non-improving epochs.
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    #restore the selected state and return the model, histories,
    #selected/stopping epochs, validation metrics, and settings.
    model.load_state_dict(best_state)

    # Wait for accelerator work to finish before stopping the timer.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

    training_time_seconds = time.perf_counter() - start_time
    print(f"Total training time (including validation): {training_time_seconds:.2f} s")
    print(f"Trainable parameters: {trainable_parameters:,}")

    return {
        "model": model,
        "training_time_seconds": training_time_seconds,
        "trainable_parameters": trainable_parameters,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "best_epoch": best_epoch,
        "stopping_epoch": stopping_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
        "patience": patience,
        "min_delta": min_delta
    }