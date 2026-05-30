"""Data loading and preprocessing for the N-BaIoT dataset.

The N-BaIoT dataset contains network traffic data from 9 IoT devices,
with benign traffic and malicious traffic from Mirai and BASHLITE/Gafgyt botnets.
Each sample has 115 features extracted from network packets.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.config import Config, config


class IoTDataset(Dataset):
    """Custom PyTorch Dataset for IoT network traffic data."""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def find_data_directory(cfg: Config = config) -> Path:
    """Find the actual data directory containing the CSV files.

    The N-BaIoT dataset from Kaggle may be organized in different ways:
    - Flat structure: data/*.csv
    - Nested structure: data/subdirectory/*.csv
    - Per-device subdirectories: data/device_name/*.csv
    """
    data_dir = cfg.DATA_DIR

    # Check if CSV files exist directly in data_dir
    csv_files = list(data_dir.glob("*.csv"))
    if csv_files:
        return data_dir

    # Check one level deeper
    for subdir in data_dir.iterdir():
        if subdir.is_dir():
            csv_files = list(subdir.glob("*.csv"))
            if csv_files:
                return subdir

    # Check two levels deeper (common with kagglehub downloads)
    for subdir in data_dir.rglob("*.csv"):
        return subdir.parent

    return data_dir


def get_device_files(data_dir: Path, device_id: int, cfg: Config = config) -> Dict[str, Path]:
    """Get all CSV file paths for a specific device.

    Handles multiple naming conventions:
    - Pattern 1: {device_id}.benign.csv, {device_id}.mirai.ack.csv
    - Pattern 2: Files in subdirectories named by device
    """
    files = {"benign": None, "attacks": []}

    # Try pattern: {device_id}.benign.csv
    benign_file = data_dir / f"{device_id}.benign.csv"
    if benign_file.exists():
        files["benign"] = benign_file

        # Find attack files for this device
        for attack_type in cfg.MIRAI_ATTACKS:
            attack_file = data_dir / f"{device_id}.mirai.{attack_type}.csv"
            if attack_file.exists():
                files["attacks"].append(attack_file)

        for attack_type in cfg.GAFGYT_ATTACKS:
            attack_file = data_dir / f"{device_id}.gafgyt.{attack_type}.csv"
            if attack_file.exists():
                files["attacks"].append(attack_file)

        return files

    # Try searching recursively for files containing the device ID
    all_csvs = list(data_dir.rglob("*.csv"))

    for csv_file in all_csvs:
        name = csv_file.name.lower()
        if name.startswith(f"{device_id}.") or name.startswith(f"{device_id}_"):
            if "benign" in name:
                files["benign"] = csv_file
            else:
                files["attacks"].append(csv_file)

    return files


def load_device_data(
    device_id: int,
    data_dir: Optional[Path] = None,
    cfg: Config = config,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and preprocess data for a specific IoT device.

    Args:
        device_id: Device identifier (1-9)
        data_dir: Path to the data directory
        cfg: Configuration object
        max_samples_per_class: Optional limit on samples per class for memory efficiency

    Returns:
        Tuple of (features, labels) as NumPy arrays
    """
    if data_dir is None:
        data_dir = find_data_directory(cfg)

    device_files = get_device_files(data_dir, device_id, cfg)

    if device_files["benign"] is None:
        raise FileNotFoundError(
            f"No benign data file found for device {device_id} in {data_dir}. "
            f"Please download the dataset first using: python download_data.py"
        )

    # Load benign data (label = 0)
    benign_df = pd.read_csv(device_files["benign"])
    if max_samples_per_class and len(benign_df) > max_samples_per_class:
        benign_df = benign_df.sample(n=max_samples_per_class, random_state=cfg.RANDOM_SEED)
    benign_labels = np.zeros(len(benign_df))

    # Load attack data (label = 1)
    attack_dfs = []
    for attack_file in device_files["attacks"]:
        try:
            df = pd.read_csv(attack_file)
            attack_dfs.append(df)
        except Exception as e:
            print(f"Warning: Could not load {attack_file}: {e}")

    if not attack_dfs:
        raise FileNotFoundError(
            f"No attack data files found for device {device_id} in {data_dir}."
        )

    attack_df = pd.concat(attack_dfs, ignore_index=True)
    if max_samples_per_class and len(attack_df) > max_samples_per_class:
        attack_df = attack_df.sample(n=max_samples_per_class, random_state=cfg.RANDOM_SEED)
    attack_labels = np.ones(len(attack_df))

    # Combine benign and attack data
    features = pd.concat([benign_df, attack_df], ignore_index=True)
    labels = np.concatenate([benign_labels, attack_labels])

    # Handle missing/infinite values
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0)

    return features.values.astype(np.float32), labels.astype(np.float32)


def prepare_device_dataloaders(
    device_id: int,
    data_dir: Optional[Path] = None,
    cfg: Config = config,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, int]:
    """Prepare train and test DataLoaders for a specific device.

    Args:
        device_id: Device identifier (1-9)
        data_dir: Path to the data directory
        cfg: Configuration object
        max_samples_per_class: Limit samples per class

    Returns:
        Tuple of (train_loader, test_loader, num_samples)
    """
    features, labels = load_device_data(device_id, data_dir, cfg, max_samples_per_class)

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=cfg.TEST_SPLIT,
        random_state=cfg.RANDOM_SEED,
        stratify=labels,
    )

    # Normalize features using StandardScaler (fit on training data only)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Create PyTorch datasets
    train_dataset = IoTDataset(X_train, y_train)
    test_dataset = IoTDataset(X_test, y_test)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    return train_loader, test_loader, len(train_dataset)


def load_all_devices_data(
    cfg: Config = config,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load data from all devices combined (for centralized training).

    Args:
        cfg: Configuration object
        max_samples_per_class: Limit samples per class per device

    Returns:
        Tuple of (features, labels) as NumPy arrays
    """
    data_dir = find_data_directory(cfg)
    all_features = []
    all_labels = []

    for device_id in cfg.DEVICE_IDS:
        try:
            features, labels = load_device_data(
                device_id, data_dir, cfg, max_samples_per_class
            )
            all_features.append(features)
            all_labels.append(labels)
            print(f"  Device {device_id}: {len(labels)} samples "
                  f"(benign: {int(sum(labels == 0))}, attack: {int(sum(labels == 1))})")
        except FileNotFoundError as e:
            print(f"  Warning: Skipping device {device_id} - {e}")

    if not all_features:
        raise FileNotFoundError(
            "No data found for any device. Please download the dataset first."
        )

    combined_features = np.vstack(all_features)
    combined_labels = np.concatenate(all_labels)

    return combined_features, combined_labels


def prepare_centralized_dataloaders(
    cfg: Config = config,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, int]:
    """Prepare centralized (combined) train and test DataLoaders.

    Args:
        cfg: Configuration object
        max_samples_per_class: Limit samples per class per device

    Returns:
        Tuple of (train_loader, test_loader, total_num_samples)
    """
    print("Loading data from all devices...")
    features, labels = load_all_devices_data(cfg, max_samples_per_class)

    print(f"\nTotal dataset: {len(labels)} samples "
          f"(benign: {int(sum(labels == 0))}, attack: {int(sum(labels == 1))})")

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=cfg.TEST_SPLIT,
        random_state=cfg.RANDOM_SEED,
        stratify=labels,
    )

    # Normalize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Create DataLoaders
    train_dataset = IoTDataset(X_train, y_train)
    test_dataset = IoTDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    return train_loader, test_loader, len(train_dataset)
