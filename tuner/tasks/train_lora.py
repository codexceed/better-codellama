#!/usr/bin/env python3
"""Training script for CodeLlama 7B fine-tuning with LoRA.

Implements two-phase training approach:
- Phase 1: General instruction tuning (epochs 1-2)
- Phase 2: Specialized software engineering training (epoch 3)
"""

import argparse
import datetime
import logging
import pathlib

import datasets
import peft
import torch
import transformers
import trl
import wandb
import yaml
from peft import peft_model
from peft.tuners import lora
from peft.utils import other as peft_utils, peft_types

from tuner import config_models
from tuner.data import preprocessing

LOGGER = logging.getLogger(__name__)


class CodeLlamaTrainer:
    """Handles CodeLlama fine-tuning with LoRA configuration."""

    def __init__(
        self,
        model_name: str = "codellama/CodeLlama-7b-Python-hf",
        output_dir: str = "./checkpoints",
        data_dir: str = "./data",
        config_file: str = "./configs/codellama_lora.yaml",
    ) -> None:
        """Initialize the trainer.

        Args:
            model_name: HuggingFace model identifier
            output_dir: Directory for saving checkpoints and results
            data_dir: Directory containing processed datasets
            config_file: Path to LoRA configuration file
        """
        self.model_name = model_name
        self.output_dir = pathlib.Path(output_dir)
        self.data_dir = pathlib.Path(data_dir)
        self.config_file = pathlib.Path(config_file)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.tokenizer: transformers.PreTrainedTokenizer | None = None
        self.model: transformers.PreTrainedModel | peft_model.PeftModel | None = None
        self.lora_config: lora.LoraConfig | None = None
        self.training_args: trl.SFTConfig | None = None

    def load_config(self) -> config_models.CodeLlamaConfig:
        """Load LoRA configuration from YAML file.

        Returns:
            Validated configuration object
        """
        with open(self.config_file, encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        return config_models.CodeLlamaConfig(**config_dict)

    def setup_model_and_tokenizer(self) -> None:
        """Initialize model and tokenizer with quantization."""
        LOGGER.info("Setting up model and tokenizer...")

        # Configure 4-bit quantization
        bnb_config = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        # Load tokenizer
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right",
        )

        # Set padding token
        assert self.tokenizer is not None, "Tokenizer should be loaded at this point"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model with quantization
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

        # Prepare model for k-bit training
        assert self.model is not None, "Model should be loaded at this point"
        self.model = peft_utils.prepare_model_for_kbit_training(self.model)

        LOGGER.info("Model loaded: %s", self.model_name)
        LOGGER.info("Model device: %s", getattr(self.model, "device", "unknown"))
        LOGGER.info("Model dtype: %s", getattr(self.model, "dtype", "unknown"))

    def setup_lora_config(self) -> None:
        """Configure LoRA parameters."""
        config = self.load_config()
        lora_params = config.lora

        self.lora_config = lora.LoraConfig(
            task_type=peft_types.TaskType.CAUSAL_LM,
            r=lora_params.r,
            lora_alpha=lora_params.lora_alpha,
            lora_dropout=lora_params.lora_dropout,
            target_modules=lora_params.target_modules,
            bias=lora_params.bias,
        )

        # Apply LoRA to model
        assert self.model is not None, "Model should be loaded before applying LoRA"
        assert self.lora_config is not None, (
            "LoRA config should be set before applying to model"
        )
        # At this point, model should be a PreTrainedModel before LoRA is applied
        if not isinstance(self.model, peft_model.PeftModel):
            self.model = peft.get_peft_model(self.model, self.lora_config)  # type: ignore

        # Print trainable parameters
        assert self.model is not None  # Type narrowing for type checker
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in self.model.parameters())

        LOGGER.info("Trainable parameters: %s", f"{trainable_params:,}")
        LOGGER.info("Total parameters: %s", f"{total_params:,}")
        LOGGER.info(
            "Trainable percentage: %.2f%%", 100 * trainable_params / total_params
        )

    def load_datasets(
        self, phase: int = 1
    ) -> tuple[datasets.Dataset, datasets.Dataset]:
        """Load training and validation datasets.

        Args:
            phase: Training phase (1 for general, 2 for specialized)

        Returns:
            Tuple of (train_dataset, eval_dataset)
        """
        LOGGER.info("Loading datasets for Phase %d...", phase)

        if phase == 1:
            # Load main processed dataset
            dataset_path = self.data_dir / "processed" / "combined_dataset"
            if not dataset_path.exists():
                LOGGER.info("Processed dataset not found. Running preprocessing...")
                self._preprocess_datasets()

            dataset_dict = datasets.load_from_disk(str(dataset_path))
            train_dataset = dataset_dict["train"]
            eval_dataset = dataset_dict["validation"]

        else:  # Phase 2
            # Load specialized dataset
            phase2_path = self.data_dir / "processed" / "phase2_dataset"
            if not phase2_path.exists():
                LOGGER.info("Phase 2 dataset not found. Running preprocessing...")
                self._preprocess_datasets()

            phase2_dataset = datasets.load_from_disk(str(phase2_path))

            # Check if it's already a Dataset or DatasetDict and handle accordingly
            if isinstance(phase2_dataset, datasets.DatasetDict):
                # If it's already split, use the existing splits
                train_dataset = phase2_dataset["train"]
                eval_dataset = phase2_dataset.get(
                    "validation", phase2_dataset.get("test", phase2_dataset["train"])
                )
            else:
                # Split phase 2 dataset (smaller, so use 80/20)
                split = phase2_dataset.train_test_split(test_size=0.2, seed=42)
                train_dataset = split["train"]
                eval_dataset = split["test"]

            # Ensure we have Dataset objects
            assert isinstance(train_dataset, datasets.Dataset), (
                "train_dataset must be a Dataset"
            )
            assert isinstance(eval_dataset, datasets.Dataset), (
                "eval_dataset must be a Dataset"
            )

        LOGGER.info("Train dataset size: %d", len(train_dataset))
        LOGGER.info("Eval dataset size: %d", len(eval_dataset))

        return train_dataset, eval_dataset  # type: ignore

    def _preprocess_datasets(self) -> None:
        """Run dataset preprocessing if needed."""
        LOGGER.info("Preprocessing datasets...")
        processor = preprocessing.DatasetPreprocessor(self.data_dir)

        # Create combined dataset
        dataset_dict = processor.combine_datasets()

        # Filter by length
        filtered_dict = datasets.DatasetDict(
            {
                "train": processor.filter_by_length(dataset_dict["train"]),
                "validation": processor.filter_by_length(dataset_dict["validation"]),
            }
        )

        # Apply tokenization
        tokenized_dict = filtered_dict.map(
            processor.tokenize_function,
            batched=True,
            remove_columns=["dataset_source", "length"],
        )

        # Save processed datasets
        output_dir = self.data_dir / "processed"
        processor.save_datasets(tokenized_dict, output_dir)

        # Create Phase 2 dataset
        phase2_dataset = processor.create_phase2_dataset(dataset_dict["train"])
        phase2_filtered = processor.filter_by_length(phase2_dataset)
        phase2_tokenized = phase2_filtered.map(
            processor.tokenize_function,
            batched=True,
            remove_columns=["dataset_source", "length"],
        )

        # Save Phase 2 dataset
        phase2_tokenized.save_to_disk(str(output_dir / "phase2_dataset"))

    def setup_training_args(self, phase: int = 1) -> None:
        """Configure training arguments for the specified phase.

        Args:
            phase: Training phase (1 or 2)
        """
        config = self.load_config()
        training_params = config.training

        # Phase-specific parameters
        if phase == 1:
            num_train_epochs = 2
            learning_rate = training_params.learning_rate
            output_subdir = "phase1"
        else:  # Phase 2
            num_train_epochs = 1
            learning_rate = config.phase2.learning_rate
            output_subdir = "phase2"

        run_name = f"codellama-lora-phase{phase}-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.training_args = trl.SFTConfig(
            output_dir=str(self.output_dir / output_subdir),
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=training_params.per_device_train_batch_size,
            per_device_eval_batch_size=training_params.per_device_eval_batch_size,
            gradient_accumulation_steps=training_params.gradient_accumulation_steps,
            learning_rate=learning_rate,
            weight_decay=training_params.weight_decay,
            warmup_ratio=training_params.warmup_ratio,
            lr_scheduler_type=training_params.lr_scheduler_type,
            logging_steps=training_params.logging_steps,
            eval_strategy="steps",
            eval_steps=training_params.eval_steps,
            save_strategy="steps",
            save_steps=training_params.save_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            dataloader_pin_memory=False,  # Can cause issues with quantized models
            fp16=True,
            gradient_checkpointing=True,
            remove_unused_columns=False,
            report_to=["wandb"] if wandb.api.api_key else [],
            run_name=run_name,
            # New SFTConfig specific parameters
            max_seq_length=2048,
            dataset_text_field=None,  # Use None for pre-tokenized datasets
        )

    def train_phase(
        self, phase: int = 1, resume_from_checkpoint: str | None = None
    ) -> None:
        """Execute training for specified phase.

        Args:
            phase: Training phase (1 for general, 2 for specialized)
            resume_from_checkpoint: Path to checkpoint to resume training from

        Raises:
            RuntimeError: If model, tokenizer, or training args are not set up
        """
        LOGGER.info("\n%s", "=" * 60)
        LOGGER.info("STARTING PHASE %d TRAINING", phase)
        LOGGER.info("%s", "=" * 60)

        # Load datasets for this phase
        train_dataset, eval_dataset = self.load_datasets(phase)

        # Setup training arguments
        self.setup_training_args(phase)

        # Initialize W&B if available
        if wandb.api.api_key and self.training_args and self.lora_config:
            wandb.init(
                project="better-codellama-python",
                name=self.training_args.run_name,
                config={
                    "phase": phase,
                    "model_name": self.model_name,
                    "lora_rank": self.lora_config.r,
                    "lora_alpha": self.lora_config.lora_alpha,
                    "train_dataset_size": len(train_dataset),
                    "eval_dataset_size": len(eval_dataset),
                },
                dir="wandb_run",
            )

        # Ensure required components are loaded
        if self.tokenizer is None or self.model is None or self.training_args is None:
            raise RuntimeError(
                "Model, tokenizer, and training args must be set up first."
            )

        # Create data collator for pre-tokenized data
        data_collator = transformers.DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Causal LM, not masked LM
        )

        # Remove text field from datasets since we have tokenized versions
        # This prevents the excessive nesting error
        columns_to_remove = ["text"] if "text" in train_dataset.features else []
        if columns_to_remove:
            train_dataset = train_dataset.remove_columns(columns_to_remove)
            eval_dataset = eval_dataset.remove_columns(columns_to_remove)

        # Initialize trainer with pre-tokenized datasets
        trainer = trl.SFTTrainer(
            model=self.model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=self.training_args,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )

        # Start training
        LOGGER.info("Starting Phase %d training...", phase)
        if self.training_args:
            LOGGER.info("Training for %d epochs", self.training_args.num_train_epochs)
            LOGGER.info(
                "Effective batch size: %d",
                self.training_args.per_device_train_batch_size
                * self.training_args.gradient_accumulation_steps,
            )

        trainer.train(resume_from_checkpoint=resume_from_checkpoint)  # pyright: ignore[reportCallIssue]
        # Save final model
        final_model_path = self.output_dir / f"final_phase{phase}"
        trainer.save_model(str(final_model_path))

        LOGGER.info("Phase %d training completed!", phase)
        LOGGER.info("Model saved to: %s", final_model_path)

        # Close W&B run
        if wandb.api.api_key:
            wandb.finish()

    def run_full_training(self, resume_from_checkpoint: str | None = None) -> None:
        """Execute complete two-phase training pipeline.

        Args:
            resume_from_checkpoint: Path to checkpoint to resume training from
        """
        LOGGER.info("🚀 Starting Better CodeLlama Fine-tuning Experiment")
        LOGGER.info("Base model: %s", self.model_name)
        LOGGER.info("Output directory: %s", self.output_dir)

        # Setup model components
        self.setup_model_and_tokenizer()
        self.setup_lora_config()

        # Phase 1: General instruction tuning
        self.train_phase(phase=1, resume_from_checkpoint=resume_from_checkpoint)

        # Phase 2: Specialized software engineering training
        LOGGER.info("\n%s", "=" * 60)
        LOGGER.info("TRANSITIONING TO PHASE 2")
        LOGGER.info("%s", "=" * 60)

        # For Phase 2, we continue from Phase 1 checkpoint
        phase1_final = self.output_dir / "final_phase1"
        if phase1_final.exists():
            LOGGER.info("Loading Phase 1 final model for Phase 2...")
            # The model already has LoRA applied, just load the checkpoint
            # This maintains the learned weights from Phase 1

        self.train_phase(phase=2)

        LOGGER.info("\n🎉 TRAINING COMPLETED!")
        LOGGER.info("Final models available:")
        LOGGER.info("  - Phase 1: %s", self.output_dir / "final_phase1")
        LOGGER.info("  - Phase 2: %s", self.output_dir / "final_phase2")


def train_model(
    config_file: str = "./configs/codellama_lora.yaml",
    phase: int | None = None,
    resume_from_checkpoint: str | None = None,
    *,
    model_name: str = "codellama/CodeLlama-7b-Python-hf",
    output_dir: str = "./checkpoints",
    data_dir: str = "./data",
) -> int:
    """Train the model with specified parameters.

    Args:
        config_file: Path to LoRA configuration file
        phase: Specific training phase (1=general, 2=specialized)
        resume_from_checkpoint: Path to checkpoint to resume from
        model_name: HuggingFace model name
        output_dir: Output directory for checkpoints
        data_dir: Data directory

    Returns:
        Exit code (0 for success)
    """
    # Initialize trainer
    trainer = CodeLlamaTrainer(
        model_name=model_name,
        output_dir=output_dir,
        data_dir=data_dir,
        config_file=config_file,
    )

    if phase:
        # Run specific phase only
        trainer.setup_model_and_tokenizer()
        trainer.setup_lora_config()
        trainer.train_phase(phase, resume_from_checkpoint=resume_from_checkpoint)
    else:
        # Run full two-phase training
        trainer.run_full_training(resume_from_checkpoint=resume_from_checkpoint)

    return 0


def main() -> int:
    """CLI entrypoint for backward compatibility.

    Returns:
        Exit code (0 for success).
    """
    parser = argparse.ArgumentParser(description="Train CodeLlama with LoRA")
    parser.add_argument(
        "--model_name",
        default="codellama/CodeLlama-7b-Python-hf",
        help="HuggingFace model name",
    )
    parser.add_argument(
        "--output_dir", default="./checkpoints", help="Output directory for checkpoints"
    )
    parser.add_argument("--data_dir", default="./data", help="Data directory")
    parser.add_argument(
        "--config_file",
        default="./configs/codellama_lora.yaml",
        help="LoRA configuration file",
    )
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2],
        help="Run specific training phase (1=general, 2=specialized)",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        help="Path to checkpoint to resume training from",
    )

    args = parser.parse_args()

    return train_model(
        config_file=args.config_file,
        phase=args.phase,
        resume_from_checkpoint=args.resume_from_checkpoint,
        model_name=args.model_name,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
