#!/usr/bin/env python3
"""Pydantic models for configuration validation."""

from typing import Any, Literal

import pydantic


class ModelConfig(pydantic.BaseModel):
    """Model configuration."""

    base_model: str = pydantic.Field(default="codellama/CodeLlama-7b-Python-hf")
    model_type: Literal["causal_lm"] = pydantic.Field(default="causal_lm")


class QuantizationConfig(pydantic.BaseModel):
    """Quantization configuration."""

    load_in_4bit: bool = pydantic.Field(default=True)
    bnb_4bit_quant_type: str = pydantic.Field(default="nf4")
    bnb_4bit_compute_dtype: str = pydantic.Field(default="bfloat16")
    bnb_4bit_use_double_quant: bool = pydantic.Field(default=True)


class LoraConfig(pydantic.BaseModel):
    """LoRA configuration."""

    r: int = pydantic.Field(default=64, ge=1)
    lora_alpha: int = pydantic.Field(default=16, ge=1)
    target_modules: list[str] = pydantic.Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "down_proj",
            "up_proj",
        ]
    )
    lora_dropout: float = pydantic.Field(default=0.1, ge=0.0, le=1.0)
    bias: Literal["none", "all", "lora_only"] = pydantic.Field(default="none")


class TrainingConfig(pydantic.BaseModel):
    """Training configuration."""

    output_dir: str = pydantic.Field(default="./checkpoints/codellama-7b-python-se")
    num_train_epochs: int = pydantic.Field(default=3, ge=1)
    per_device_train_batch_size: int = pydantic.Field(default=2, ge=1)
    per_device_eval_batch_size: int = pydantic.Field(default=2, ge=1)
    gradient_accumulation_steps: int = pydantic.Field(default=8, ge=1)
    learning_rate: float = pydantic.Field(default=2e-4, gt=0.0, le=1.0)
    lr_scheduler_type: str = pydantic.Field(default="cosine")
    warmup_ratio: float = pydantic.Field(default=0.03, ge=0.0, le=1.0)
    weight_decay: float = pydantic.Field(default=0.001, ge=0.0, le=1.0)
    max_seq_length: int = pydantic.Field(default=2048, ge=1)

    # Memory optimization
    dataloader_pin_memory: bool = pydantic.Field(default=False)
    gradient_checkpointing: bool = pydantic.Field(default=True)
    fp16: bool = pydantic.Field(default=True)

    # Monitoring
    logging_steps: int = pydantic.Field(default=25, ge=1)
    eval_steps: int = pydantic.Field(default=500, ge=1)
    save_steps: int = pydantic.Field(default=500, ge=1)
    evaluation_strategy: str = pydantic.Field(default="steps")
    save_strategy: str = pydantic.Field(default="steps")
    load_best_model_at_end: bool = pydantic.Field(default=True)
    metric_for_best_model: str = pydantic.Field(default="eval_loss")

    # Experiment tracking
    report_to: str = pydantic.Field(default="wandb")
    run_name: str = pydantic.Field(default="codellama-7b-python-se-v1")

    @pydantic.validator("learning_rate", pre=True)
    def parse_learning_rate(cls, v: Any) -> float:  # noqa: N805 # pylint: disable=no-self-argument
        """Parse learning rate from string or float.

        Args:
            v: The input value (string or float).

        Returns:
            The parsed learning rate as a float.
        """
        if isinstance(v, str):
            return float(v)
        return v


class DatasetConfig(pydantic.BaseModel):
    """Dataset configuration."""

    name: str
    weight: float = pydantic.Field(ge=0.0, le=1.0)


class DatasetsConfig(pydantic.BaseModel):
    """Datasets configuration."""

    evol_instruct_code: DatasetConfig = pydantic.Field(
        default_factory=lambda: DatasetConfig(
            name="nickrosh/Evol-Instruct-Code-80k-v1", weight=0.5
        )
    )
    code_alpaca: DatasetConfig = pydantic.Field(
        default_factory=lambda: DatasetConfig(
            name="sahil2801/CodeAlpaca-20k", weight=0.25
        )
    )
    python_code_instructions: DatasetConfig = pydantic.Field(
        default_factory=lambda: DatasetConfig(
            name="iamtarun/python_code_instructions_18k_alpaca", weight=0.25
        )
    )


class Phase2Config(pydantic.BaseModel):
    """Phase 2 training configuration."""

    learning_rate: float = pydantic.Field(default=1e-4, gt=0.0, le=1.0)
    filter_criteria: dict[str, Any] = pydantic.Field(
        default_factory=lambda: {
            "min_length": 1000,
            "keywords": [
                "design pattern",
                "refactor",
                "architecture",
                "test",
                "debugging",
                "optimization",
            ],
        }
    )

    @pydantic.validator("learning_rate", pre=True)
    def parse_learning_rate(cls, v: Any) -> float:  # noqa: N805 # pylint: disable=no-self-argument
        """Parse learning rate from string or float.

        Args:
            v: The input value (string or float).

        Returns:
            The parsed learning rate as a float.
        """
        if isinstance(v, str):
            return float(v)
        return v


class EvaluationConfig(pydantic.BaseModel):
    """Evaluation configuration."""

    baseline_tasks: list[str] = pydantic.Field(
        default_factory=lambda: ["humaneval", "mbpp"]
    )
    target_improvements: dict[str, float] = pydantic.Field(
        default_factory=lambda: {
            "humaneval_pass_at_1": 0.35,
            "mbpp_pass_at_1": 0.45,
        }
    )


class CodeLlamaConfig(pydantic.BaseModel):
    """Complete CodeLlama configuration."""

    model: ModelConfig = pydantic.Field(default_factory=ModelConfig)
    quantization: QuantizationConfig = pydantic.Field(
        default_factory=QuantizationConfig
    )
    lora: LoraConfig = pydantic.Field(default_factory=LoraConfig)
    training: TrainingConfig = pydantic.Field(default_factory=TrainingConfig)
    datasets: DatasetsConfig = pydantic.Field(default_factory=DatasetsConfig)
    phase2: Phase2Config = pydantic.Field(default_factory=Phase2Config)
    evaluation: EvaluationConfig = pydantic.Field(default_factory=EvaluationConfig)
