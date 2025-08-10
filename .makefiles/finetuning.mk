# Better CodeLlama Project - Training and Evaluation Targets
# This file contains all training and evaluation related make targets

.PHONY: preprocess train train-p1 train-p2 eval-baseline eval-se eval-all setup-wandb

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