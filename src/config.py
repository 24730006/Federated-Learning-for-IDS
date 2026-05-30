"""Configuration parameters for the Federated Learning IDS."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Config:
    """Configuration class for FL-IDS hyperparameters."""

    # Federated Learning settings
    NUM_CLIENTS: int = 9
    NUM_ROUNDS: int = 10
    LOCAL_EPOCHS: int = 5
    BATCH_SIZE: int = 64
    LEARNING_RATE: float = 0.001

    # Model architecture
    INPUT_DIM: int = 115
    HIDDEN_DIMS: List[int] = field(default_factory=lambda: [64, 32])
    OUTPUT_DIM: int = 1  # Binary classification
    DROPOUT_RATE: float = 0.3

    # Data settings
    TEST_SPLIT: float = 0.2
    RANDOM_SEED: int = 42

    # Paths
    DATA_DIR: Path = field(default_factory=lambda: Path("data"))
    RESULTS_DIR: Path = field(default_factory=lambda: Path("results"))

    # Device IDs in the N-BaIoT dataset
    DEVICE_IDS: List[int] = field(default_factory=lambda: list(range(1, 10)))

    # Attack types in the dataset
    MIRAI_ATTACKS: List[str] = field(
        default_factory=lambda: ["ack", "scan", "syn", "udp", "udpplain"]
    )
    GAFGYT_ATTACKS: List[str] = field(
        default_factory=lambda: ["combo", "junk", "scan", "tcp", "udp"]
    )

    def __post_init__(self):
        """Ensure directories exist."""
        self.DATA_DIR = Path(self.DATA_DIR)
        self.RESULTS_DIR = Path(self.RESULTS_DIR)


# Default configuration instance
config = Config()
