"""Centralized training baseline for comparison with Federated Learning.

This script trains the same IDS model on combined data from all 9 IoT devices,
providing a centralized baseline to compare against the federated approach.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import Config, config
from src.dataset import prepare_centralized_dataloaders
from src.model import create_model
from src.utils import (
    calculate_metrics,
    evaluate_model,
    plot_confusion_matrix,
    plot_training_curves,
    print_metrics,
    save_results,
    train_one_epoch,
)


def run_centralized_training(
    cfg: Config = config,
    max_samples_per_class: int = None,
    num_epochs: int = None,
):
    """Run centralized training on combined data from all devices.

    Args:
        cfg: Configuration object
        max_samples_per_class: Optional limit on samples per class per device
        num_epochs: Total training epochs (default: NUM_ROUNDS * LOCAL_EPOCHS)
    """
    print("=" * 60)
    print(" Centralized Training Baseline for IoT IDS")
    print(" Training on combined data from all devices")
    print("=" * 60)

    # Set random seed
    torch.manual_seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)

    # Calculate total epochs to match FL training effort
    if num_epochs is None:
        num_epochs = cfg.NUM_ROUNDS * cfg.LOCAL_EPOCHS

    # Step 1: Load combined data
    print(f"\n[1/3] Loading combined data from all devices...")
    train_loader, test_loader, total_samples = prepare_centralized_dataloaders(
        cfg=cfg, max_samples_per_class=max_samples_per_class
    )
    print(f"  Training samples: {total_samples}")
    print(f"  Test samples: {len(test_loader.dataset)}")

    # Step 2: Train the model
    print(f"\n[2/3] Training centralized model...")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {cfg.BATCH_SIZE}")
    print(f"  Learning rate: {cfg.LEARNING_RATE}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model = create_model(cfg)
    model.to(device)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

    # Training loop
    train_losses = []
    test_losses = []
    test_accuracies = []

    start_time = time.time()

    for epoch in range(num_epochs):
        # Train one epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        # Evaluate every few epochs or at the end
        if (epoch + 1) % cfg.LOCAL_EPOCHS == 0 or epoch == num_epochs - 1:
            test_loss, metrics = evaluate_model(model, test_loader, device)
            test_losses.append(test_loss)
            test_accuracies.append(metrics["accuracy"])
            print(
                f"  Epoch {epoch + 1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f}, "
                f"Test Loss: {test_loss:.4f}, "
                f"Accuracy: {metrics['accuracy']:.4f}, "
                f"F1: {metrics['f1_score']:.4f}"
            )

    training_time = time.time() - start_time
    print(f"\n  Training completed in {training_time:.2f} seconds")

    # Step 3: Final evaluation
    print(f"\n[3/3] Final evaluation...")
    final_loss, final_metrics = evaluate_model(model, test_loader, device)
    print_metrics(final_metrics, "Centralized Training - Final Results")

    # Get predictions for confusion matrix
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features).squeeze()
            preds = (outputs >= 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Save results
    results = {
        "method": "centralized",
        "num_epochs": num_epochs,
        "training_time_seconds": training_time,
        "train_losses": train_losses,
        "test_losses": test_losses,
        "test_accuracies": test_accuracies,
        "final_metrics": final_metrics,
        "final_loss": final_loss,
    }

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_results(results, "centralized_results.json", cfg.RESULTS_DIR)

    # Plot training curves
    plot_training_curves(
        losses=train_losses,
        accuracies=None,
        title="Centralized Training - Loss Curve",
        save_path=cfg.RESULTS_DIR / "centralized_training_curves.png",
    )

    # Plot confusion matrix
    plot_confusion_matrix(
        y_true=all_labels,
        y_pred=all_preds,
        title="Centralized Model - Confusion Matrix",
        save_path=cfg.RESULTS_DIR / "centralized_confusion_matrix.png",
    )

    # Save model
    model_path = cfg.RESULTS_DIR / "centralized_model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"  Model saved to: {model_path}")

    print("\n" + "=" * 60)
    print(" Centralized Training Complete!")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_centralized_training()
