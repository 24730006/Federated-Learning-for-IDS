"""Main script to run Federated Learning simulation for IDS.

This script uses Flower's simulation API to run federated training
across 9 IoT device clients using the N-BaIoT dataset.
"""

import time
from pathlib import Path
from typing import Dict

import flwr as fl
import numpy as np
import torch

from src.client import create_client_fn
from src.config import Config, config
from src.dataset import prepare_device_dataloaders
from src.model import create_model, set_parameters
from src.server import create_strategy, get_server_config
from src.utils import (
    evaluate_model,
    plot_confusion_matrix,
    plot_training_curves,
    print_metrics,
    save_results,
)


def run_federated_simulation(cfg: Config = config, max_samples_per_class: int = None):
    """Run the complete federated learning simulation.

    Args:
        cfg: Configuration object
        max_samples_per_class: Optional limit on samples per class per device
    """
    print("=" * 60)
    print(" Federated Learning for IoT Intrusion Detection System")
    print(" Using N-BaIoT Dataset with Flower Framework")
    print("=" * 60)

    # Set random seed for reproducibility
    torch.manual_seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)

    # Step 1: Load data for all devices
    print("\n[1/4] Loading data for all IoT devices...")
    train_loaders: Dict[int, torch.utils.data.DataLoader] = {}
    test_loaders: Dict[int, torch.utils.data.DataLoader] = {}
    num_samples: Dict[int, int] = {}

    for device_id in cfg.DEVICE_IDS:
        try:
            train_loader, test_loader, n_samples = prepare_device_dataloaders(
                device_id=device_id,
                cfg=cfg,
                max_samples_per_class=max_samples_per_class,
            )
            train_loaders[device_id] = train_loader
            test_loaders[device_id] = test_loader
            num_samples[device_id] = n_samples
            print(f"  Device {device_id}: {n_samples} training samples loaded")
        except FileNotFoundError as e:
            print(f"  Warning: Could not load data for device {device_id}: {e}")

    if not train_loaders:
        print("\nError: No data loaded. Please download the dataset first:")
        print("  python download_data.py")
        return

    active_devices = list(train_loaders.keys())
    print(f"\n  Total active devices: {len(active_devices)}")
    print(f"  Total training samples: {sum(num_samples.values())}")

    # Step 2: Configure and run FL simulation
    print(f"\n[2/4] Starting federated simulation...")
    print(f"  Number of rounds: {cfg.NUM_ROUNDS}")
    print(f"  Local epochs per round: {cfg.LOCAL_EPOCHS}")
    print(f"  Batch size: {cfg.BATCH_SIZE}")
    print(f"  Learning rate: {cfg.LEARNING_RATE}")

    # Create client function and strategy
    client_fn = create_client_fn(train_loaders, test_loaders, cfg)
    strategy = create_strategy(cfg)

    start_time = time.time()

    # Run Flower simulation
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=len(active_devices),
        config=get_server_config(cfg),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    training_time = time.time() - start_time
    print(f"\n  Training completed in {training_time:.2f} seconds")

    # Step 3: Extract and display results
    print("\n[3/4] Extracting results...")

    # Get losses and metrics from history
    losses_distributed = [
        loss for _, loss in history.losses_distributed
    ] if history.losses_distributed else []

    accuracies = []
    if history.metrics_distributed:
        for _, metrics in history.metrics_distributed.get("accuracy", []):
            accuracies.append(metrics)

    # Print per-round results
    if losses_distributed:
        print("\n  Per-round results:")
        for i, loss in enumerate(losses_distributed):
            acc_str = f", Accuracy: {accuracies[i]:.4f}" if i < len(accuracies) else ""
            print(f"    Round {i + 1}: Loss = {loss:.4f}{acc_str}")

    # Final evaluation using the global model
    print("\n[4/4] Final evaluation...")

    # Get final model parameters from strategy
    if history.losses_distributed:
        final_model = create_model(cfg)
        # The final parameters can be obtained by creating a fresh client
        # and evaluating with the last round's aggregated parameters
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        final_model.to(device)

        # Evaluate on each device's test data
        all_preds = []
        all_labels = []
        total_loss = 0.0
        total_samples = 0

        for device_id in active_devices:
            loss, metrics = evaluate_model(
                final_model, test_loaders[device_id], device
            )
            n = len(test_loaders[device_id].dataset)
            total_loss += loss * n
            total_samples += n
            print(f"  Device {device_id} - Accuracy: {metrics['accuracy']:.4f}, "
                  f"F1: {metrics['f1_score']:.4f}")

    # Save results
    results = {
        "method": "federated",
        "num_rounds": cfg.NUM_ROUNDS,
        "num_clients": len(active_devices),
        "local_epochs": cfg.LOCAL_EPOCHS,
        "training_time_seconds": training_time,
        "losses_per_round": losses_distributed,
        "accuracies_per_round": accuracies,
        "final_loss": losses_distributed[-1] if losses_distributed else None,
        "final_accuracy": accuracies[-1] if accuracies else None,
    }

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_results(results, "federated_results.json", cfg.RESULTS_DIR)

    # Plot training curves
    if losses_distributed:
        plot_training_curves(
            losses=losses_distributed,
            accuracies=accuracies if accuracies else None,
            title="Federated Learning Training Curves (FedAvg)",
            save_path=cfg.RESULTS_DIR / "fl_training_curves.png",
        )

    print("\n" + "=" * 60)
    print(" Federated Learning Simulation Complete!")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_federated_simulation()
