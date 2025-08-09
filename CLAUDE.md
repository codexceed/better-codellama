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
- **Target Modules**: Attention projections + feed-forward layers
- **Rank**: 64 (higher than typical for code patterns)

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
- Use `ruff` for linting and formatting
- Use `pyright` for type checking
- Follow Google Python Style Guide conventions
- Maintain clean git history

### Project Structure
```
src/           # Core implementation
scripts/       # Training/evaluation scripts
data/          # Dataset processing
configs/       # Training configurations
checkpoints/   # Model saves
results/       # Evaluation outputs
```

## Commands Reference

### Development Tools
```bash
# Format and lint
ruff format .
ruff check .

# Type checking
pyright

# Install dependencies
uv pip install -e ".[dev]"
```

### Training Commands
```bash
# Baseline evaluation
lm_eval --model hf --model_args pretrained=codellama/CodeLlama-7b-Python-hf,dtype=float16 --tasks humaneval,mbpp --batch_size 8

# Training (to be implemented)
python scripts/train.py --config configs/codellama_lora.yaml
```

## Experiment Status

**Current Phase**: Initial setup and repository structure
**Next Steps**: 
1. Dataset preprocessing pipeline
2. Training script implementation  
3. Evaluation framework setup
4. Baseline performance measurement

## Notes

- This is a learning-focused experiment - understanding the process is as important as results
- Conservative approach chosen over aggressive optimization to ensure completion
- RTX 4080 Super memory constraints are primary limiting factor
- Will use W&B for experiment tracking
- Use `uv` for python installations