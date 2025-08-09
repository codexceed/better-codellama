# Better CodeLlama Project Makefile
# Main makefile that includes all sub-makefiles

.PHONY: help

# Default target
help:
	@echo "Better CodeLlama Project - Available Commands:"
	@echo ""
	@echo "🧹 Code Quality & Linting:"
	@echo "  make format      - Format code with ruff"
	@echo "  make lint        - Run ruff linter"
	@echo "  make lint-fix    - Fix linting issues automatically"
	@echo "  make type-check  - Run pyright type checker"
	@echo "  make pylint      - Run pylint"
	@echo "  make security    - Run bandit security scanner"
	@echo "  make lint-all    - Run all linters and formatters"
	@echo "  make check       - Quick validation (no formatting)"
	@echo ""
	@echo "📊 Data & Training:"
	@echo "  make preprocess  - Preprocess datasets for training"
	@echo "  make train       - Run complete two-phase LoRA training"
	@echo "  make train-p1    - Run Phase 1 training only"
	@echo "  make train-p2    - Run Phase 2 training only"
	@echo ""
	@echo "🎯 Evaluation:"
	@echo "  make eval-baseline    - Run baseline HumanEval/MBPP evaluation"
	@echo "  make eval-se         - Run software engineering evaluation"
	@echo "  make eval-all        - Run comprehensive evaluation"
	@echo ""
	@echo "🚀 Setup & Development:"
	@echo "  make setup-wandb - Setup Weights & Biases tracking"
	@echo "  make install     - Install dependencies"
	@echo "  make install-dev - Install dev dependencies"
	@echo ""

# Data preprocessing
preprocess:
	@echo "📊 Preprocessing datasets..."
	python scripts/preprocess_data.py

# Training targets
train:
	@echo "🚀 Starting complete two-phase training..."
	python scripts/run_training.py

train-p1:
	@echo "🚀 Starting Phase 1 training..."
	python scripts/train_lora.py --phase 1

train-p2:
	@echo "🚀 Starting Phase 2 training..."
	python scripts/train_lora.py --phase 2

# Evaluation targets
eval-baseline:
	@echo "📊 Running baseline evaluation..."
	python scripts/baseline_eval.py

eval-se:
	@echo "🎯 Running software engineering evaluation..."
	@echo "Usage: make eval-se MODEL_PATH=./checkpoints/final_phase2"

eval-all:
	@echo "📈 Running comprehensive evaluation..."
	@echo "Usage: make eval-all MODEL_PATH=./checkpoints/final_phase2"

# Setup targets
setup-wandb:
	@echo "🔧 Setting up Weights & Biases..."
	python scripts/setup_wandb.py

# Include sub-makefiles
include .makefiles/lint.mk
include .makefiles/requirements.mk

# Dependency installation
install: requirements

install-dev: dev-requirements