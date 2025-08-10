# Better CodeLlama Project - Training and Evaluation Targets
# This file contains all training and evaluation related make targets

.PHONY: preprocess train train-p1 train-p2 train-resume eval-baseline eval-se eval-all setup-wandb

# Data preprocessing
preprocess:
	@echo "📊 Preprocessing datasets..."
	python -m tuner preprocess

# Training targets
train:
	@echo "🚀 Starting complete two-phase training..."
	python -m tuner train

train-p1:
	@echo "🚀 Starting Phase 1 training..."
	python -m tuner train --phase 1

train-p2:
	@echo "🚀 Starting Phase 2 training..."
	python -m tuner train --phase 2

# Resume training from checkpoint
train-resume:
	@if [ -z "$(CHECKPOINT)" ]; then \
		echo "❌ Error: CHECKPOINT variable is required"; \
		echo "Usage: make train-resume CHECKPOINT=checkpoints/phase1/checkpoint-2000"; \
		exit 1; \
	fi
	@echo "🔄 Resuming training from checkpoint: $(CHECKPOINT)"
	python -m tuner train --resume_from_checkpoint $(CHECKPOINT)

# Evaluation targets
eval-baseline:
	@echo "📊 Running baseline evaluation..."
	python -m tuner baseline

eval-se:
	@echo "🎯 Running software engineering evaluation..."
	python -m tuner se-eval

eval-all:
	@echo "📈 Running comprehensive evaluation..."
	python -m tuner evaluate

# Setup targets
setup-wandb:
	@echo "🔧 Setting up Weights & Biases..."
	python scripts/setup_wandb.py