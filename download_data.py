"""Script to download the N-BaIoT dataset from Kaggle.

The N-BaIoT dataset contains network traffic data from 9 IoT devices,
including both benign and malicious traffic (Mirai and BASHLITE/Gafgyt botnets).

Dataset: https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset
"""

import os
import shutil
import sys
from pathlib import Path


def download_with_kagglehub():
    """Download the dataset using kagglehub."""
    try:
        import kagglehub

        print("Downloading N-BaIoT dataset using kagglehub...")
        print("This may take several minutes depending on your internet connection.")
        print()

        # Download the dataset
        path = kagglehub.dataset_download("mkashifn/nbaiot-dataset")
        print(f"\nDataset downloaded to: {path}")

        # Copy/link to local data directory
        data_dir = Path("data")
        data_dir.mkdir(exist_ok=True)

        # Create a symlink or copy the data
        source_path = Path(path)
        if source_path.exists():
            # Copy CSV files to data directory
            csv_files = list(source_path.rglob("*.csv"))
            if csv_files:
                print(f"\nFound {len(csv_files)} CSV files. Copying to data/ directory...")
                for csv_file in csv_files:
                    dest = data_dir / csv_file.name
                    if not dest.exists():
                        shutil.copy2(csv_file, dest)
                print(f"Done! Data is available in: {data_dir.absolute()}")
            else:
                print(f"\nNo CSV files found in {source_path}")
                print(f"Please check the downloaded path and manually copy files to data/")
        else:
            print(f"\nDownload path does not exist: {source_path}")

        return True

    except ImportError:
        return False
    except Exception as e:
        print(f"Error downloading with kagglehub: {e}")
        return False


def download_with_opendatasets():
    """Download the dataset using opendatasets."""
    try:
        import opendatasets as od

        print("Downloading N-BaIoT dataset using opendatasets...")
        print("You will need your Kaggle credentials (username and API key).")
        print("Get them from: https://www.kaggle.com/settings -> API -> Create New Token")
        print()

        url = "https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset"
        od.download(url, data_dir="data")
        print("\nDataset downloaded to: data/")
        return True

    except ImportError:
        return False
    except Exception as e:
        print(f"Error downloading with opendatasets: {e}")
        return False


def print_manual_instructions():
    """Print manual download instructions."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║         Manual Download Instructions                         ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  1. Go to: https://www.kaggle.com/datasets/mkashifn/        ║
║     nbaiot-dataset                                           ║
║                                                              ║
║  2. Click "Download" button                                  ║
║                                                              ║
║  3. Extract the ZIP file into the 'data/' directory          ║
║                                                              ║
║  Expected file structure:                                    ║
║    data/                                                     ║
║    ├── 1.benign.csv                                          ║
║    ├── 1.mirai.ack.csv                                       ║
║    ├── 1.mirai.scan.csv                                      ║
║    ├── 1.mirai.syn.csv                                       ║
║    ├── 1.mirai.udp.csv                                       ║
║    ├── 1.mirai.udpplain.csv                                  ║
║    ├── 1.gafgyt.combo.csv                                    ║
║    ├── 1.gafgyt.junk.csv                                     ║
║    ├── 1.gafgyt.scan.csv                                     ║
║    ├── 1.gafgyt.tcp.csv                                      ║
║    ├── 1.gafgyt.udp.csv                                      ║
║    ├── 2.benign.csv                                          ║
║    ├── ...                                                   ║
║    └── 9.gafgyt.udp.csv                                      ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝

Alternative: Set up Kaggle API credentials:
  1. Create ~/.kaggle/kaggle.json with your credentials:
     {"username": "your_username", "key": "your_api_key"}
  2. Run: chmod 600 ~/.kaggle/kaggle.json
  3. Then run this script again
""")


def verify_data():
    """Verify that the dataset has been downloaded correctly."""
    data_dir = Path("data")

    if not data_dir.exists():
        return False

    # Look for CSV files (directly or in subdirectories)
    csv_files = list(data_dir.rglob("*.csv"))

    if not csv_files:
        return False

    print(f"\nDataset verification:")
    print(f"  Found {len(csv_files)} CSV files")

    # Check for device files
    devices_found = set()
    for csv_file in csv_files:
        name = csv_file.name
        if name[0].isdigit() and "." in name:
            device_id = name.split(".")[0]
            if device_id.isdigit():
                devices_found.add(int(device_id))

    if devices_found:
        print(f"  Devices found: {sorted(devices_found)}")
        print(f"  Dataset appears to be correctly structured!")
        return True

    print(f"  Warning: Could not identify device-specific files")
    print(f"  Files found: {[f.name for f in csv_files[:5]]}...")
    return False


def main():
    """Main function to download the N-BaIoT dataset."""
    print("=" * 60)
    print(" N-BaIoT Dataset Downloader")
    print(" IoT Network Traffic Dataset for Intrusion Detection")
    print("=" * 60)

    # Check if data already exists
    if verify_data():
        print("\n  Dataset is already downloaded and verified!")
        response = input("  Download again? (y/N): ").strip().lower()
        if response != "y":
            return

    # Create data directory
    Path("data").mkdir(exist_ok=True)

    # Try kagglehub first
    print("\n--- Attempting download with kagglehub ---")
    if download_with_kagglehub():
        if verify_data():
            print("\nSuccess! Dataset downloaded and verified.")
            return
    else:
        print("kagglehub not available or failed.")

    # Try opendatasets
    print("\n--- Attempting download with opendatasets ---")
    if download_with_opendatasets():
        if verify_data():
            print("\nSuccess! Dataset downloaded and verified.")
            return
    else:
        print("opendatasets not available or failed.")

    # Fallback to manual instructions
    print("\nAutomatic download failed. Please download manually:")
    print_manual_instructions()


if __name__ == "__main__":
    main()
