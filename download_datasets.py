#!/usr/bin/env python3
"""
Script to download RoboMME datasets from Hugging Face.
This uses the Hugging Face Hub API to download dataset files.
"""

import os
import sys
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
from huggingface_hub import login
import tqdm

def download_dataset(repo_id, target_dir, repo_type="dataset"):
    """
    Download a dataset from Hugging Face.
    
    Args:
        repo_id: Hugging Face repository ID (e.g., "Yinpei/robomme_data_h5")
        target_dir: Directory to download the files to
        repo_type: Type of repository ("dataset" or "model")
    """
    print(f"\n{'='*60}")
    print(f"Downloading {repo_id}")
    print(f"Target directory: {target_dir}")
    print(f"{'='*60}\n")
    
    try:
        # Download the entire repository
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            local_dir=target_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print(f"✓ Successfully downloaded {repo_id} to {target_dir}")
        return True
    except Exception as e:
        print(f"✗ Error downloading {repo_id}: {e}")
        return False

def main():
    """Main function to download all datasets."""
    # Define datasets to download
    datasets = [
        {
            "repo_id": "Yinpei/robomme_data_h5",
            "target_dir": "data/data/robomme_data_h5",
            "repo_type": "dataset"
        },
        {
            "repo_id": "Yinpei/robomme_preprocessed_data",
            "target_dir": "data/data/robomme_preprocessed_data",
            "repo_type": "dataset"
        }
    ]
    
    print("="*60)
    print("RoboMME Dataset Downloader")
    print("="*60)
    print("\nThis will download approximately 808.6 GB of data:")
    print("  - H5 format data: ~477.4 GB")
    print("  - Preprocessed data: ~331.2 GB")
    print("\nMake sure you have sufficient disk space and a stable")
    print("internet connection before proceeding.")
    print("="*60)
    
    # Skip confirmation for automated execution
    print("\nProceeding with download...")
    
    # Check if Hugging Face token is needed
    print("\nNote: Some datasets may require authentication.")
    print("If you encounter permission errors, you may need to:")
    print("1. Create a Hugging Face account at https://huggingface.co/")
    print("2. Accept the dataset license terms")
    print("3. Login using: huggingface-cli login")
    print()
    
    # Download each dataset
    success_count = 0
    for dataset in datasets:
        if download_dataset(**dataset):
            success_count += 1
    
    # Summary
    print("\n" + "="*60)
    print("Download Summary")
    print("="*60)
    print(f"Successfully downloaded: {success_count}/{len(datasets)} datasets")
    
    if success_count == len(datasets):
        print("\n✓ All datasets downloaded successfully!")
        print("\nNext steps:")
        print("1. If you downloaded preprocessed data, run:")
        print("   uv run scripts/unzip_data.py data/data/robomme_preprocessed_data")
        print("2. Compute normalization statistics:")
        print("   uv run scripts/compute_norm_stats.py --config-name mme_vla_suite --repo-id robomme --dataset-path='data/data/robomme_preprocessed_data'")
    else:
        print("\n✗ Some datasets failed to download. Please check the errors above.")
        print("You may need to authenticate with Hugging Face or accept dataset licenses.")

if __name__ == "__main__":
    main()