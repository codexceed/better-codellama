# .makefiles/requirements.mk - Dependency management
.PHONY: requirements dev-requirements sync-requirements uv-update

# Auto-update uv to latest version
uv-update:
	@echo "🔄 Updating uv to latest version..."
	@curl -LsSf https://astral.sh/uv/install.sh | sh
	@echo "✅ uv updated to latest version."

# Install production dependencies
requirements: uv-update
	@echo "📦 Installing production dependencies..."
	uv pip install -e .
	@echo "✅ Production dependencies installed."

# Install all dependencies, including development
dev-requirements: uv-update
	@echo "🛠️ Installing development dependencies..."
	uv pip install -e ".[dev]"
	@echo "✅ Development dependencies installed."

# Alias for dev-requirements
sync-requirements: dev-requirements
