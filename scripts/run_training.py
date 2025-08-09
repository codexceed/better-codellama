#!/usr/bin/env python3
"""Simple launcher script for CodeLlama LoRA training.

This script handles environment setup and launches the main training.
"""

import os
import pathlib
import subprocess
import sys


def setup_environment():
    """Setup environment variables and paths."""
    # Set CUDA visible devices if needed
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Optimize CUDA settings for memory efficiency
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

    # Set tokenizers parallelism to avoid warnings
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    print("Environment setup complete:")
    print(
        f"  CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}"
    )
    print(
        f"  PYTORCH_CUDA_ALLOC_CONF: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'Not set')}"
    )


def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import datasets
        import peft
        import torch
        import transformers
        import trl
        import wandb

        print("✅ All required packages found")
        print(f"  PyTorch: {torch.__version__}")
        print(f"  Transformers: {transformers.__version__}")
        print(f"  PEFT: {peft.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(
                f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install dependencies with: pip install -e .")
        sys.exit(1)


def check_data_and_model():
    """Check if required data and model files exist."""
    project_root = pathlib.Path(__file__).parent.parent

    # Check model
    model_path = project_root / "models" / "codellama-7b-python"
    if not model_path.exists():
        print("❌ Model not found. Please download CodeLlama-7b-Python-hf first.")
        return False

    # Check config
    config_path = project_root / "configs" / "codellama_lora.yaml"
    if not config_path.exists():
        print("❌ Configuration file not found.")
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
        print(f"❌ Missing datasets: {missing_datasets}")
        print("Please download required datasets first.")
        return False

    print("✅ Data and model files verified")
    return True


def launch_training():
    """Launch the training script."""
    script_path = pathlib.Path(__file__).parent / "train_lora.py"

    print("\n" + "=" * 60)
    print("🚀 LAUNCHING CODELLAMA LORA TRAINING")
    print("=" * 60)
    print(f"Training script: {script_path}")
    print("Starting two-phase training pipeline...")
    print("=" * 60)

    # Execute training script
    try:
        result = subprocess.run([sys.executable, str(script_path)], check=True)

        print("\n🎉 TRAINING COMPLETED SUCCESSFULLY!")

    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed with exit code: {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        sys.exit(1)


def main():
    """Main launcher function."""
    print("Better CodeLlama Fine-tuning - Training Launcher")
    print("=" * 50)

    # Setup environment
    setup_environment()

    # Check dependencies
    check_dependencies()

    # Verify data and models
    if not check_data_and_model():
        sys.exit(1)

    # Launch training
    launch_training()


if __name__ == "__main__":
    main()
