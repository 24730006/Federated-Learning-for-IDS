"""Utility functions for metrics calculation, plotting, and result saving."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import Config, config


def calculate_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Calculate classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels (binary)

    Returns:
        Dictionary with accuracy, precision, recall, and F1-score
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Metrics") -> None:
    """Print metrics in a formatted manner."""
    print(f"\n{'='*50}")
    print(f" {title}")
    print(f"{'='*50}")
    for name, value in metrics.items():
        print(f"  {name:>12s}: {value:.4f}")
    print(f"{'='*50}\n")


def evaluate_model(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, Dict[str, float]]:
    """Evaluate model on a data loader and return loss and metrics.

    Args:
        model: PyTorch model
        data_loader: DataLoader for evaluation
        device: Device to run evaluation on

    Returns:
        Tuple of (average_loss, metrics_dict)
    """
    model.eval()
    criterion = torch.nn.BCELoss()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for features, labels in data_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features).squeeze()
            loss = criterion(outputs, labels)
            total_loss += loss.item() * len(labels)

            # Convert probabilities to binary predictions
            preds = (outputs >= 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(all_labels)
    metrics = calculate_metrics(np.array(all_labels), np.array(all_preds))

    return avg_loss, metrics


def plot_training_curves(
    losses: List[float],
    accuracies: Optional[List[float]] = None,
    title: str = "Federated Learning Training Curves",
    save_path: Optional[Path] = None,
) -> None:
    """Plot training loss and accuracy curves over rounds.

    Args:
        losses: Loss values per round
        accuracies: Optional accuracy values per round
        title: Plot title
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(1, 2 if accuracies else 1, figsize=(12, 5))

    if accuracies:
        # Loss plot
        axes[0].plot(range(1, len(losses) + 1), losses, "b-o", linewidth=2, markersize=6)
        axes[0].set_xlabel("Round", fontsize=12)
        axes[0].set_ylabel("Loss", fontsize=12)
        axes[0].set_title("Training Loss per Round", fontsize=14)
        axes[0].grid(True, alpha=0.3)

        # Accuracy plot
        axes[1].plot(
            range(1, len(accuracies) + 1), accuracies, "g-o", linewidth=2, markersize=6
        )
        axes[1].set_xlabel("Round", fontsize=12)
        axes[1].set_ylabel("Accuracy", fontsize=12)
        axes[1].set_title("Accuracy per Round", fontsize=14)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1])
    else:
        axes.plot(range(1, len(losses) + 1), losses, "b-o", linewidth=2, markersize=6)
        axes.set_xlabel("Round", fontsize=12)
        axes.set_ylabel("Loss", fontsize=12)
        axes.set_title("Training Loss per Round", fontsize=14)
        axes.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight="bold")
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to: {save_path}")

    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Optional[Path] = None,
) -> None:
    """Plot confusion matrix heatmap.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        title: Plot title
        save_path: Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Attack"],
        yticklabels=["Benign", "Attack"],
        annot_kws={"size": 14},
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved to: {save_path}")

    plt.close()


def save_results(
    results: Dict,
    filename: str = "results.json",
    results_dir: Optional[Path] = None,
) -> Path:
    """Save results dictionary to a JSON file.

    Args:
        results: Dictionary of results to save
        filename: Name of the output file
        results_dir: Directory to save results in

    Returns:
        Path to the saved file
    """
    if results_dir is None:
        results_dir = config.RESULTS_DIR

    results_dir.mkdir(parents=True, exist_ok=True)
    save_path = results_dir / filename

    # Convert numpy types to Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, Path):
            return str(obj)
        return obj

    serializable_results = json.loads(
        json.dumps(results, default=convert)
    )

    with open(save_path, "w") as f:
        json.dump(serializable_results, f, indent=2)

    print(f"Results saved to: {save_path}")
    return save_path


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device = torch.device("cpu"),
) -> float:
    """Train model for one epoch.

    Args:
        model: PyTorch model
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on

    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_samples = 0

    for features, labels in train_loader:
        features, labels = features.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(features).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        num_samples += len(labels)

    return total_loss / num_samples
