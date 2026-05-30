"""PyTorch Neural Network model for Intrusion Detection."""

from collections import OrderedDict
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.config import Config, config


class IDSModel(nn.Module):
    """Feedforward Neural Network for binary classification of network traffic.

    Architecture: Input(115) -> Hidden(64, ReLU, Dropout) -> Hidden(32, ReLU, Dropout) -> Output(1, Sigmoid)
    """

    def __init__(self, cfg: Config = config):
        super(IDSModel, self).__init__()

        layers = []
        input_dim = cfg.INPUT_DIM

        # Build hidden layers
        for hidden_dim in cfg.HIDDEN_DIMS:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(cfg.DROPOUT_RATE))
            input_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(input_dim, cfg.OUTPUT_DIM))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(x)


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as a list of NumPy arrays.

    Used by Flower to retrieve model weights for aggregation.
    """
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Set model parameters from a list of NumPy arrays.

    Used by Flower to update the model with aggregated weights.
    """
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def create_model(cfg: Config = config) -> nn.Module:
    """Create and return a new IDS model instance."""
    return IDSModel(cfg)
