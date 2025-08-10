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
	@echo "  make train-resume CHECKPOINT=path - Resume training from checkpoint"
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

# Include sub-makefiles
include .makefiles/lint.mk
include .makefiles/requirements.mk
include .makefiles/finetuning.mk

# Dependency installation
install: requirements

install-dev: dev-requirements