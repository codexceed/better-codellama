# Better CodeLlama

Fine-tuning CodeLlama 7B for enhanced Python software engineering capabilities.

## Overview

This project fine-tunes CodeLlama 7B using LoRA (Low-Rank Adaptation) to improve performance on Python software engineering tasks including:

- Architectural patterns and design principles
- Code review and refactoring
- Debugging and testing strategies
- Professional development practices

## Hardware Requirements

- GPU: RTX 4080 Super (16GB VRAM) or equivalent
- RAM: 32GB system RAM
- Storage: ~50GB for models, datasets, and checkpoints

## Setup

1. **Environment**:
   ```bash
   conda create -n better-codellama python=3.10
   conda activate better-codellama
   ```

2. **Install dependencies**:
   ```bash
   pip install -e ".[dev]"
   ```

3. **Install PyTorch with CUDA**:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

## Project Structure

```
better-codellama/
├── src/                    # Source code
├── scripts/                # Training and evaluation scripts
├── data/                   # Dataset processing
├── configs/                # Training configurations
├── checkpoints/            # Model checkpoints
└── results/                # Evaluation results
```

## Usage

Training and evaluation scripts will be added as the project develops.

## Goals

- **Baseline**: CodeLlama 7B (~29% HumanEval Pass@1)
- **Target**: 35-40% HumanEval Pass@1 with improved software engineering practices

## License

MIT