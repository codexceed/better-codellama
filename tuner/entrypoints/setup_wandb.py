#!/usr/bin/env python3
"""Setup script for Weights & Biases experiment tracking."""

import json
import pathlib

import wandb


def setup_wandb() -> bool:
    """Setup Weights & Biases for experiment tracking.

    Returns:
        bool: True if W&B is available and configured, False otherwise.
    """

    print("🔧 Setting up Weights & Biases")
    print("=" * 40)

    # Check if already logged in
    try:
        # Try to get API key
        api_key = wandb.api.api_key
        if api_key:
            print("✅ Already logged in to W&B")
            print(f"   API Key: {api_key[:8]}...")

            # Test connection
            wandb.login()
            print("✅ W&B connection verified")
            return True

    except (AttributeError, ValueError, ImportError):
        print("🔐 Not logged in to W&B")

    print("\n📝 To use W&B experiment tracking:")
    print("1. Create a free account at https://wandb.ai")
    print("2. Get your API key from https://wandb.ai/settings")
    print("3. Run: wandb login")
    print("4. Or set WANDB_API_KEY environment variable")

    # Ask if user wants to login now
    try:
        response = input("\nWould you like to login to W&B now? (y/N): ")
        if response.lower() in ["y", "yes"]:
            wandb.login()
            print("✅ W&B login successful!")
            return True

        print("⚠️  Training will continue without W&B tracking")
        print("   (You can still login later with 'wandb login')")
        return False

    except (KeyboardInterrupt, EOFError):
        print("\n⚠️  Skipping W&B setup")
        return False


def create_wandb_config():
    """Create a default W&B configuration."""

    project_root = pathlib.Path(__file__).parent.parent
    wandb_dir = project_root / "wandb_config"
    wandb_dir.mkdir(exist_ok=True)

    # Create default config
    config = {
        "project_name": "better-codellama",
        "entity": None,  # Will use default
        "notes": "CodeLlama 7B fine-tuning for Python software engineering",
        "tags": ["codellama", "lora", "python", "fine-tuning"],
        "save_code": True,
        "log_model": True,
    }

    config_file = wandb_dir / "wandb_config.json"
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"📄 Created W&B config: {config_file}")
    print("   You can customize this file if needed")


def main() -> bool:
    """Main setup function.

    Returns:
        bool: True if W&B setup was successful, False otherwise.
    """
    print("Better CodeLlama - W&B Setup")
    print("=" * 30)

    # Setup W&B
    wandb_available = setup_wandb()

    # Create config file
    create_wandb_config()

    print("\n✅ W&B setup completed")
    print(f"   Tracking enabled: {wandb_available}")

    if wandb_available:
        print("\n🚀 You're ready to track experiments!")
        print("   Your training runs will be logged to:")
        print("   https://wandb.ai/your-username/better-codellama")

    return wandb_available


if __name__ == "__main__":
    main()
