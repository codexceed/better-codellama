# Better CodeLlama Project Context

## Project Overview

This is a fine-tuning experiment to enhance CodeLlama 7B for Python software engineering tasks. The primary goal is learning-focused experimentation with practical improvements in code quality and software engineering practices.

## Hardware Setup

- **GPU**: RTX 4080 Super (16GB VRAM, Ada Lovelace architecture)
- **CPU**: Ryzen 7 7800x3D
- **RAM**: 32GB
- **Platform**: WSL2 on Windows

## Experiment Plan

Following the CodeLlama fine-tuning plan from `brainstorming/claude/llm_finetuning_codellama.md`:

### Key Technical Decisions
- **Base Model**: `codellama/CodeLlama-7b-Python-hf`
- **Method**: LoRA (Low-Rank Adaptation) with PEFT
- **Quantization**: 4-bit (NF4) for memory efficiency
- **Target Modules**: q_proj, k_proj, v_proj, o_proj, gate_proj, down_proj, up_proj
- **Rank**: 64 (higher than typical for code patterns)
- **Two-Phase Training**: General instruction tuning → Specialized SE training

### Datasets
1. **Evol-Instruct-Code** (80k examples) - Complex coding problems
2. **Code Alpaca** (20k examples) - Instruction following
3. **Python Code Instructions** (18k examples) - Python-specific patterns
4. **Custom SE Dataset** - Design patterns, code review, testing

### Training Configuration
- **Epochs**: 3 (phased training)
- **Batch Size**: 2 per device, 8 gradient accumulation steps
- **Learning Rate**: 2e-4 → 1e-4 (adaptive)
- **Sequence Length**: 2048 tokens
- **Memory Optimizations**: FP16, gradient checkpointing

## Success Criteria

### Quantitative
- HumanEval Pass@1: +5% improvement (29% → 35%+)
- MBPP Pass@1: +5% improvement (38% → 45%+)
- Training stability without OOM errors

### Qualitative
- Better architectural pattern suggestions
- Improved code review capabilities
- Enhanced debugging methodology
- Professional coding practices

## Development Guidelines

### Code Quality
- Use the `code-quality` agent to ensure acceptable coding standards.

### Logging System
- **Configuration**: Uses `logging.yaml` for structured logging setup

### Project Structure
```
tuner/                    # Core implementation package
├── __init__.py           # Package initialization with centralized logging setup
├── __main__.py           # Makes package executable with python -m tuner
├── main.py               # Main CLI interface with unified command routing
├── exceptions.py         # Custom exception classes
├── logging_utils.py      # Centralized logging configuration
├── data/                 # Dataset processing
│   ├── __init__.py
│   └── preprocessing.py  # Dataset preprocessing pipeline
├── training/             # Training components
│   └── __init__.py
├── evaluation/           # Evaluation components
│   └── __init__.py
└── tasks/                # Task implementation modules
    ├── __init__.py
    ├── baseline_eval.py          # Baseline performance measurement
    ├── eval_software_engineering.py  # SE-focused evaluation
    ├── preprocess_data.py        # Dataset preprocessing script
    ├── run_evaluation.py         # Evaluation runner
    ├── run_training.py           # Training runner
    └── train_lora.py             # LoRA training implementation

configs/                  # Training configurations
└── codellama_lora.yaml  # Main LoRA configuration

data/                    # Raw and processed datasets
├── processed/           # Preprocessed datasets ready for training
└── [dataset sources]    # Raw dataset files

checkpoints/             # Model saves and training artifacts
results/                # Evaluation outputs
```

## Commands Reference

### Development Tools
```bash
# Format, lint, type-checking
make lint-all

# Install dependencies
make dev-requirements
```

### Training Commands

```bash
# Pre-training validation (run before expensive training)
python scripts/sanity_check.py                # Validate entire training setup quickly

# Unified CLI interface (preferred method)
python -m tuner preprocess                     # Preprocess datasets
python -m tuner baseline                       # Baseline evaluation
python -m tuner train --config configs/codellama_lora.yaml  # Two-phase training
python -m tuner train --phase 1               # General instruction tuning only
python -m tuner train --phase 2               # Specialized SE training only
python -m tuner evaluate --model checkpoints/phase1  # Run evaluation
python -m tuner se-eval                        # Software engineering evaluation

# Make commands (alternative method)
make preprocess           # Preprocess datasets
make eval-baseline        # Baseline evaluation
make train                # Complete two-phase training
make train-p1             # Phase 1: General instruction tuning
make train-p2             # Phase 2: Specialized SE training
make eval-se              # Software engineering evaluation
make eval-all             # Comprehensive evaluation
```

## Notes

- This is a learning-focused experiment - understanding the process is as important as results
- Conservative approach chosen over aggressive optimization to ensure completion
- RTX 4080 Super memory constraints are primary limiting factor
- Will use W&B for experiment tracking
- Use `uv` for python installations
- Always check code quality after coding changes via code-quality agent.