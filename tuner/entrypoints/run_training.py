#!/usr/bin/env python3
"""Simple launcher script for CodeLlama LoRA training.

This script handles environment setup and launches the main training.
"""

import logging
import os
import pathlib
import subprocess
import sys

LOGGER = logging.getLogger(__name__)


def setup_environment():
    """Setup environment variables and paths."""
    # Set CUDA visible devices if needed
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Optimize CUDA settings for memory efficiency
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

    # Set tokenizers parallelism to avoid warnings
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    LOGGER.info("Environment setup complete:")
    LOGGER.info(
        "  CUDA_VISIBLE_DEVICES: %s", os.environ.get("CUDA_VISIBLE_DEVICES", "Not set")
    )
    LOGGER.info(
        "  PYTORCH_CUDA_ALLOC_CONF: %s",
        os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "Not set"),
    )


def check_data_and_model() -> bool:
    """Check if required data and model files exist.

    Returns:
        bool: True if all required files exist, False otherwise.
    """
    project_root = pathlib.Path(__file__).parent.parent

    # Check model
    model_path = project_root / "models" / "codellama-7b-python"
    if not model_path.exists():
        LOGGER.error(
            "❌ Model not found. Please download CodeLlama-7b-Python-hf first."
        )
        return False

    # Check config
    config_path = project_root / "configs" / "codellama_lora.yaml"
    if not config_path.exists():
        LOGGER.error("❌ Configuration file not found.")
        return False

    # Check if data exists
    data_dir = project_root / "data"
    required_datasets = [
        "evol-instruct-code-80k",
        "code-alpaca-20k",
        "python-code-instructions-18k",
    ]

    missing_datasets = []
    for dataset in required_datasets:
        if not (data_dir / dataset).exists():
            missing_datasets.append(dataset)

    if missing_datasets:
        LOGGER.error("❌ Missing datasets: %s", missing_datasets)
        LOGGER.error("Please download required datasets first.")
        return False

    LOGGER.info("✅ Data and model files verified")
    return True


def launch_training():
    """Launch the training script."""
    script_path = pathlib.Path(__file__).parent / "train_lora.py"

    LOGGER.info("\n%s", "=" * 60)
    LOGGER.info("🚀 LAUNCHING CODELLAMA LORA TRAINING")
    LOGGER.info("=" * 60)
    LOGGER.info("Training script: %s", script_path)
    LOGGER.info("Starting two-phase training pipeline...")
    LOGGER.info("=" * 60)

    # Execute training script
    try:
        subprocess.run([sys.executable, str(script_path)], check=True)

        LOGGER.info("\n🎉 TRAINING COMPLETED SUCCESSFULLY!")

    except subprocess.CalledProcessError as e:
        LOGGER.error("\n❌ Training failed with exit code: %s", e.returncode)
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        LOGGER.warning("\n⏹️ Training interrupted by user")
        sys.exit(1)


def main():
    """Main launcher function."""
    LOGGER.info("Better CodeLlama Fine-tuning - Training Launcher")
    LOGGER.info("=" * 50)

    # Setup environment
    setup_environment()

    # Verify data and models
    if not check_data_and_model():
        sys.exit(1)

    # Launch training
    launch_training()


if __name__ == "__main__":
    main()
