"""Flower Federated Learning server configuration for IDS."""

from typing import Callable, Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
from flwr.common import Metrics, Parameters, ndarrays_to_parameters
from flwr.server.strategy import FedAvg

from src.config import Config, config
from src.model import create_model, get_parameters


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Compute weighted average of metrics from all clients.

    This function is used as the aggregation function for evaluation metrics.
    Each client's metrics are weighted by their number of samples.

    Args:
        metrics: List of (num_samples, metrics_dict) tuples from each client

    Returns:
        Weighted average metrics dictionary
    """
    total_samples = sum(num_samples for num_samples, _ in metrics)

    if total_samples == 0:
        return {}

    # Weighted average for each metric
    weighted_metrics = {}
    metric_names = ["accuracy", "precision", "recall", "f1_score"]

    for name in metric_names:
        values = [
            num_samples * m.get(name, 0.0)
            for num_samples, m in metrics
            if name in m
        ]
        if values:
            weighted_metrics[name] = sum(values) / total_samples

    return weighted_metrics


def fit_metrics_aggregation(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate training metrics from all clients.

    Args:
        metrics: List of (num_samples, metrics_dict) tuples from each client

    Returns:
        Aggregated training metrics
    """
    total_samples = sum(num_samples for num_samples, _ in metrics)

    if total_samples == 0:
        return {}

    # Weighted average loss
    weighted_loss = sum(
        num_samples * m.get("loss", 0.0) for num_samples, m in metrics
    )

    return {
        "train_loss": weighted_loss / total_samples,
        "total_samples": total_samples,
    }


def create_strategy(cfg: Config = config) -> FedAvg:
    """Create the FedAvg strategy for federated learning.

    Args:
        cfg: Configuration object

    Returns:
        Configured FedAvg strategy
    """
    # Initialize model to get initial parameters
    model = create_model(cfg)
    initial_parameters = ndarrays_to_parameters(get_parameters(model))

    strategy = FedAvg(
        # Fraction of clients to sample per round
        fraction_fit=1.0,  # Use all clients for training
        fraction_evaluate=1.0,  # Use all clients for evaluation
        # Minimum number of clients
        min_fit_clients=cfg.NUM_CLIENTS,
        min_evaluate_clients=cfg.NUM_CLIENTS,
        min_available_clients=cfg.NUM_CLIENTS,
        # Metrics aggregation functions
        evaluate_metrics_aggregation_fn=weighted_average,
        fit_metrics_aggregation_fn=fit_metrics_aggregation,
        # Initial model parameters
        initial_parameters=initial_parameters,
        # Configuration function for clients
        on_fit_config_fn=lambda server_round: {
            "local_epochs": cfg.LOCAL_EPOCHS,
            "server_round": server_round,
        },
        on_evaluate_config_fn=lambda server_round: {
            "server_round": server_round,
        },
    )

    return strategy


def get_server_config(cfg: Config = config) -> fl.server.ServerConfig:
    """Create the server configuration.

    Args:
        cfg: Configuration object

    Returns:
        Server configuration with number of rounds
    """
    return fl.server.ServerConfig(num_rounds=cfg.NUM_ROUNDS)
