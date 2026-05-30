"""Flower Federated Learning client for IoT Intrusion Detection."""

from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import Config, config
from src.model import IDSModel, create_model, get_parameters, set_parameters
from src.utils import evaluate_model, train_one_epoch


class IDSClient(fl.client.NumPyClient):
    """Flower client for federated IDS training.

    Each client represents one IoT device with its own local dataset.
    """

    def __init__(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device_id: int,
        cfg: Config = config,
    ):
        """Initialize the FL client.

        Args:
            train_loader: DataLoader for local training data
            test_loader: DataLoader for local test data
            device_id: Identifier of the IoT device
            cfg: Configuration object
        """
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device_id = device_id
        self.cfg = cfg

        # Create local model
        self.model = create_model(cfg)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Loss function and optimizer
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg.LEARNING_RATE
        )

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """Return current model parameters as NumPy arrays."""
        return get_parameters(self.model)

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Set model parameters from NumPy arrays received from server."""
        set_parameters(self.model, parameters)

    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        """Train the model on local data.

        Args:
            parameters: Global model parameters from the server
            config: Configuration from the server (may contain epochs, lr, etc.)

        Returns:
            Tuple of (updated_parameters, num_samples, metrics_dict)
        """
        # Update local model with global parameters
        self.set_parameters(parameters)

        # Get training configuration (server may override local epochs)
        epochs = config.get("local_epochs", self.cfg.LOCAL_EPOCHS)

        # Local training
        total_loss = 0.0
        for epoch in range(epochs):
            epoch_loss = train_one_epoch(
                self.model,
                self.train_loader,
                self.optimizer,
                self.criterion,
                self.device,
            )
            total_loss += epoch_loss

        avg_loss = total_loss / epochs
        num_samples = len(self.train_loader.dataset)

        # Return updated parameters, number of training samples, and metrics
        return (
            get_parameters(self.model),
            num_samples,
            {"loss": avg_loss, "device_id": self.device_id},
        )

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        """Evaluate the model on local test data.

        Args:
            parameters: Global model parameters from the server
            config: Configuration from the server

        Returns:
            Tuple of (loss, num_samples, metrics_dict)
        """
        # Update local model with global parameters
        self.set_parameters(parameters)

        # Evaluate on local test data
        loss, metrics = evaluate_model(self.model, self.test_loader, self.device)
        num_samples = len(self.test_loader.dataset)

        return (
            loss,
            num_samples,
            {
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "device_id": self.device_id,
            },
        )


def create_client_fn(
    train_loaders: Dict[int, DataLoader],
    test_loaders: Dict[int, DataLoader],
    cfg: Config = config,
):
    """Create a client function for Flower simulation.

    Args:
        train_loaders: Dictionary mapping device_id to training DataLoader
        test_loaders: Dictionary mapping device_id to test DataLoader
        cfg: Configuration object

    Returns:
        A function that creates a client given a context (Flower >= 1.8 API)
    """

    def client_fn(context) -> fl.client.Client:
        """Create a Flower client for the given context.

        Supports both the new Context-based API and legacy string cid.
        """
        # Handle both new Context API and legacy string cid
        if hasattr(context, "node_config"):
            # New Flower API: context is a Context object
            cid = str(context.node_config.get("partition-id", 0))
        else:
            # Legacy API: context is a string cid
            cid = str(context)

        # Map string cid to device_id (cid is "0", "1", ..., "8")
        device_id = cfg.DEVICE_IDS[int(cid)]
        return IDSClient(
            train_loader=train_loaders[device_id],
            test_loader=test_loaders[device_id],
            device_id=device_id,
            cfg=cfg,
        ).to_client()

    return client_fn
