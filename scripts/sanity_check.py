#!/usr/bin/env python3
"""Sanity check script for CodeLlama training setup.

This script validates the entire training pipeline without running a full training loop:
- Hardware compatibility (GPU, memory)
- Model loading and quantization
- Dataset loading and preprocessing
- Training configuration validation
- LoRA setup verification
- Memory usage estimation

Run this before starting long training runs to catch issues early.
"""

import argparse
import gc
import logging
import pathlib
import sys
import traceback
from typing import Any

import psutil
import torch
import yaml
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)

# Add project root to path
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import after path modification  # noqa: E402
from tuner.logging_utils import setup_logging


class SanityChecker:
    """Validates training setup without running full training."""

    def __init__(self, config_path: str = "configs/codellama_lora.yaml") -> None:
        """Initialize sanity checker.

        Args:
            config_path: Path to training configuration file
        """
        self.config_path = pathlib.Path(config_path)
        self.config: dict[str, Any] = {}
        self.model = None
        self.tokenizer = None
        self.dataset = None

        # Setup logging
        setup_logging()
        self.logger = logging.getLogger(__name__)

    def load_config(self) -> bool:
        """Load and validate training configuration.

        Returns:
            True if config is valid, False otherwise
        """
        try:
            self.logger.info("Loading configuration from %s", self.config_path)

            if not self.config_path.exists():
                self.logger.error("Config file not found: %s", self.config_path)
                return False

            with open(self.config_path, encoding="utf-8") as f:
                self.config = yaml.safe_load(f)

            # Validate required sections
            required_sections = ["model", "quantization", "lora", "training"]
            for section in required_sections:
                if section not in self.config:
                    self.logger.error("Missing required config section: %s", section)
                    return False

            self.logger.info("✓ Configuration loaded successfully")
            return True

        except Exception as e:
            self.logger.error("Failed to load config: %s", e)
            return False

    def check_hardware(self) -> bool:
        """Check hardware requirements and availability.

        Returns:
            True if hardware is adequate, False otherwise
        """
        try:
            self.logger.info("Checking hardware requirements...")

            # Check CUDA availability
            if not torch.cuda.is_available():
                self.logger.error("CUDA not available - GPU required for training")
                return False

            # Get GPU info
            device_count = torch.cuda.device_count()
            if device_count == 0:
                self.logger.error("No CUDA devices found")
                return False

            for i in range(device_count):
                props = torch.cuda.get_device_properties(i)
                memory_gb = props.total_memory / (1024**3)
                self.logger.info("GPU %d: %s (%.1f GB VRAM)", i, props.name, memory_gb)

                # Minimum memory check (12GB recommended for 7B model with 4-bit)
                if memory_gb < 10:
                    self.logger.warning(
                        "GPU %d has limited VRAM (%.1f GB)", i, memory_gb
                    )

            # Check system RAM
            ram_gb = psutil.virtual_memory().total / (1024**3)
            self.logger.info("System RAM: %.1f GB", ram_gb)

            if ram_gb < 16:
                self.logger.warning("Limited system RAM (%.1f GB)", ram_gb)

            self.logger.info("✓ Hardware check completed")
            return True

        except Exception as e:
            self.logger.error("Hardware check failed: %s", e)
            return False

    def test_model_loading(self) -> bool:
        """Test model and tokenizer loading with quantization.

        Returns:
            True if model loads successfully, False otherwise
        """
        try:
            self.logger.info("Testing model loading...")

            model_name = self.config["model"]["base_model"]
            self.logger.info("Loading model: %s", model_name)

            # Setup quantization config
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=self.config["quantization"]["load_in_4bit"],
                bnb_4bit_quant_type=self.config["quantization"]["bnb_4bit_quant_type"],
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=self.config["quantization"][
                    "bnb_4bit_use_double_quant"
                ],
            )

            # Load tokenizer first (lighter)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.logger.info("✓ Tokenizer loaded successfully")

            # Test model loading (most memory intensive)
            torch.cuda.empty_cache()
            gc.collect()

            initial_memory = torch.cuda.memory_allocated() / (1024**3)
            self.logger.info("Initial GPU memory: %.2f GB", initial_memory)

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )

            post_load_memory = torch.cuda.memory_allocated() / (1024**3)
            self.logger.info(
                "Post-load GPU memory: %.2f GB (+%.2f GB)",
                post_load_memory,
                post_load_memory - initial_memory,
            )

            self.logger.info("✓ Model loaded successfully")
            return True

        except Exception as e:
            self.logger.error("Model loading failed: %s", e)
            self.logger.error("Traceback: %s", traceback.format_exc())
            return False

    def test_lora_setup(self) -> bool:
        """Test LoRA configuration and model wrapping.

        Returns:
            True if LoRA setup succeeds, False otherwise
        """
        try:
            if self.model is None:
                self.logger.error("Model not loaded - run test_model_loading first")
                return False

            self.logger.info("Testing LoRA setup...")

            # Create LoRA config
            lora_config = LoraConfig(
                r=self.config["lora"]["r"],
                lora_alpha=self.config["lora"]["lora_alpha"],
                target_modules=self.config["lora"]["target_modules"],
                lora_dropout=self.config["lora"]["lora_dropout"],
                bias=self.config["lora"]["bias"],
                task_type="CAUSAL_LM",
            )

            # Apply LoRA
            pre_lora_memory = torch.cuda.memory_allocated() / (1024**3)
            self.model = get_peft_model(self.model, lora_config)  # type: ignore[arg-type]
            post_lora_memory = torch.cuda.memory_allocated() / (1024**3)

            self.logger.info(
                "LoRA memory overhead: %.2f GB", post_lora_memory - pre_lora_memory
            )

            # Print trainable parameters info
            trainable_params, total_params = self.model.get_nb_trainable_parameters()
            trainable_pct = 100 * trainable_params / total_params

            self.logger.info(
                "Trainable parameters: %d (%.2f%%)", trainable_params, trainable_pct
            )
            self.logger.info("Total parameters: %d", total_params)

            self.logger.info("✓ LoRA setup successful")
            return True

        except Exception as e:
            self.logger.error("LoRA setup failed: %s", e)
            return False

    def test_dataset_loading(self) -> bool:
        """Test dataset loading and basic preprocessing.

        Returns:
            True if dataset loads successfully, False otherwise
        """
        try:
            self.logger.info("Testing dataset loading...")

            # Check for processed datasets first
            processed_dir = pathlib.Path("data/processed/combined_dataset")
            if processed_dir.exists():
                self.logger.info("Loading processed dataset from %s", processed_dir)
                self.dataset = load_from_disk(str(processed_dir))

                if hasattr(self.dataset, "keys"):
                    self.logger.info("Dataset splits: %s", list(self.dataset.keys()))
                    for split, data in self.dataset.items():
                        self.logger.info("  %s: %d samples", split, len(data))
                else:
                    self.logger.info("Dataset loaded: %d samples", len(self.dataset))

                # Test a few samples
                if "train" in self.dataset:
                    sample = self.dataset["train"][0]
                    self.logger.info("Sample keys: %s", list(sample.keys()))

                    if "text" in sample:
                        text_len = len(sample["text"])
                        self.logger.info("Sample text length: %d chars", text_len)

            else:
                self.logger.warning("No processed dataset found at %s", processed_dir)
                self.logger.info("You may need to run: python -m tuner preprocess")
                return False

            self.logger.info("✓ Dataset loading successful")
            return True

        except Exception as e:
            self.logger.error("Dataset loading failed: %s", e)
            return False

    def test_tokenization(self) -> bool:
        """Test tokenization with sample data.

        Returns:
            True if tokenization works, False otherwise
        """
        try:
            if self.tokenizer is None or self.dataset is None:
                self.logger.error("Tokenizer or dataset not loaded")
                return False

            self.logger.info("Testing tokenization...")

            # Get sample text
            if "train" not in self.dataset:
                self.logger.error("No train split in dataset")
                return False

            sample = self.dataset["train"][0]
            if "text" not in sample:
                self.logger.error("No 'text' field in sample")
                return False

            text = sample["text"][:1000]  # Use first 1000 chars

            # Test tokenization
            tokens = self.tokenizer.encode(text, return_tensors="pt")
            token_count = tokens.shape[1]

            self.logger.info("Sample text (first 100 chars): %s...", text[:100])
            self.logger.info("Token count: %d", token_count)

            # Test max sequence length
            max_seq_len = self.config["training"]["max_seq_length"]
            if token_count > max_seq_len:
                self.logger.info(
                    "Sample exceeds max_seq_length (%d), will be truncated", max_seq_len
                )

            # Test decoding
            decoded = self.tokenizer.decode(tokens[0], skip_special_tokens=True)
            if decoded.strip() == text.strip():
                self.logger.info("✓ Round-trip tokenization successful")
            else:
                self.logger.warning("Round-trip tokenization mismatch")

            self.logger.info("✓ Tokenization test successful")
            return True

        except Exception as e:
            self.logger.error("Tokenization test failed: %s", e)
            return False

    def test_training_args(self) -> bool:
        """Test training arguments creation.

        Returns:
            True if training args are valid, False otherwise
        """
        try:
            self.logger.info("Testing training arguments...")

            training_config = self.config["training"]

            # Create training arguments
            training_args = TrainingArguments(
                output_dir=training_config["output_dir"],
                num_train_epochs=training_config["num_train_epochs"],
                per_device_train_batch_size=training_config[
                    "per_device_train_batch_size"
                ],
                per_device_eval_batch_size=training_config[
                    "per_device_eval_batch_size"
                ],
                gradient_accumulation_steps=training_config[
                    "gradient_accumulation_steps"
                ],
                learning_rate=training_config["learning_rate"],
                lr_scheduler_type=training_config["lr_scheduler_type"],
                warmup_ratio=training_config["warmup_ratio"],
                weight_decay=training_config["weight_decay"],
                dataloader_pin_memory=training_config["dataloader_pin_memory"],
                gradient_checkpointing=training_config["gradient_checkpointing"],
                fp16=training_config["fp16"],
                logging_steps=training_config["logging_steps"],
                eval_steps=training_config["eval_steps"],
                save_steps=training_config["save_steps"],
                eval_strategy=training_config["evaluation_strategy"],
                save_strategy=training_config["save_strategy"],
                load_best_model_at_end=training_config["load_best_model_at_end"],
                metric_for_best_model=training_config["metric_for_best_model"],
                report_to=training_config.get("report_to", "none"),
                run_name=training_config.get("run_name", "test-run"),
            )

            # Calculate effective batch size
            effective_batch_size = (
                training_args.per_device_train_batch_size
                * training_args.gradient_accumulation_steps
                * torch.cuda.device_count()
            )

            self.logger.info("Effective batch size: %d", effective_batch_size)
            if self.dataset is not None and "train" in self.dataset:
                self.logger.info(
                    "Total training steps per epoch: ~%d",
                    len(self.dataset["train"]) // effective_batch_size,
                )

            self.logger.info("✓ Training arguments created successfully")
            return True

        except Exception as e:
            self.logger.error("Training arguments test failed: %s", e)
            return False

    def estimate_memory_usage(self) -> bool:
        """Estimate memory usage during training.

        Returns:
            True if estimates computed, False otherwise
        """
        try:
            self.logger.info("Estimating memory usage...")

            if self.model is None:
                self.logger.warning("Model not loaded - skipping memory estimation")
                return True

            current_memory = torch.cuda.memory_allocated() / (1024**3)
            max_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)

            # Rough estimates for training overhead
            batch_size = self.config["training"]["per_device_train_batch_size"]
            seq_len = self.config["training"]["max_seq_length"]

            # Estimate additional memory for gradients and optimizer states
            gradient_memory = current_memory * 0.5  # Rough estimate
            optimizer_memory = current_memory * 1.0  # Adam needs ~2x model params
            activation_memory = (batch_size * seq_len * 4096 * 2) / (
                1024**3
            )  # Rough estimate

            total_estimated = (
                current_memory + gradient_memory + optimizer_memory + activation_memory
            )

            self.logger.info("Current model memory: %.2f GB", current_memory)
            self.logger.info("Estimated gradient memory: %.2f GB", gradient_memory)
            self.logger.info("Estimated optimizer memory: %.2f GB", optimizer_memory)
            self.logger.info("Estimated activation memory: %.2f GB", activation_memory)
            self.logger.info("Total estimated memory: %.2f GB", total_estimated)
            self.logger.info("Available GPU memory: %.2f GB", max_memory)

            if total_estimated > max_memory * 0.9:  # Leave 10% buffer
                self.logger.warning(
                    "⚠️  Estimated memory usage is very close to GPU limit!"
                )
                self.logger.warning("Consider reducing batch size or sequence length")
            else:
                self.logger.info("✓ Memory usage within acceptable limits")

            return True

        except Exception as e:
            self.logger.error("Memory estimation failed: %s", e)
            return False

    def cleanup(self) -> None:
        """Clean up loaded models and free memory."""
        self.logger.info("Cleaning up...")

        if self.model is not None:
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        if self.dataset is not None:
            del self.dataset
            self.dataset = None

        torch.cuda.empty_cache()
        gc.collect()

    def run_all_checks(self) -> bool:
        """Run all sanity checks.

        Returns:
            True if all checks pass, False otherwise
        """
        self.logger.info("=" * 60)
        self.logger.info("CodeLlama Training Sanity Check")
        self.logger.info("=" * 60)

        checks = [
            ("Configuration Loading", self.load_config),
            ("Hardware Check", self.check_hardware),
            ("Model Loading", self.test_model_loading),
            ("LoRA Setup", self.test_lora_setup),
            ("Dataset Loading", self.test_dataset_loading),
            ("Tokenization", self.test_tokenization),
            ("Training Arguments", self.test_training_args),
            ("Memory Estimation", self.estimate_memory_usage),
        ]

        passed = 0
        total = len(checks)

        for check_name, check_func in checks:
            self.logger.info("-" * 40)
            self.logger.info("Running: %s", check_name)

            try:
                if check_func():
                    self.logger.info("✓ %s: PASSED", check_name)
                    passed += 1
                else:
                    self.logger.error("✗ %s: FAILED", check_name)

            except Exception as e:
                self.logger.error("✗ %s: ERROR - %s", check_name, e)

        # Final cleanup
        self.cleanup()

        # Summary
        self.logger.info("=" * 60)
        self.logger.info("Summary: %d/%d checks passed", passed, total)

        if passed == total:
            self.logger.info("🎉 All checks passed! Training setup looks good.")
            return True

        self.logger.error(
            "❌ %d checks failed. Fix issues before training.", total - passed
        )
        return False


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Sanity check CodeLlama training setup"
    )
    parser.add_argument(
        "--config",
        default="configs/codellama_lora.yaml",
        help="Path to training configuration file",
    )

    args = parser.parse_args()

    checker = SanityChecker(args.config)
    success = checker.run_all_checks()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
