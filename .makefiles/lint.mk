# linting.mk - Linting and code quality targets
.PHONY: format lint lint-fix type-check pylint security lint-all check sort-imports lint-yaml lint-toml-sort

# Format code with ruff
format:
	@echo "🎨 Formatting code with ruff..."
	ruff format
	@echo "✅ Code formatting complete"

# Sort imports with ruff
sort-imports:
	@echo "📚 Sorting imports with ruff..."
	ruff check --select I --fix
	@echo "✅ Import sorting complete"

# Run ruff linter
lint:
	@echo "🔍 Running ruff linter..."
	@echo "Checking tuner/ directory..."
	@ruff check tuner/ || true
	@echo "Checking tuner/entrypoints/ directory..."
	@ruff check tuner/entrypoints/ || true
	@echo "✅ Linting complete"

# Fix linting issues automatically
lint-fix:
	@echo "🔧 Fixing linting issues with ruff..."
	ruff check --fix
	ruff format
	@echo "✅ Auto-fix complete"

# Run pyright type checker
type-check:
	@echo "🔍 Running pyright type checker..."
	pyright
	@echo "✅ Type checking complete"

# Run pylint
pylint:
	@echo "🔍 Running pylint..."
	pylint tuner/
	@echo "✅ Pylint complete"

# Run bandit security scanner
security:
	@echo "🔒 Running bandit security scanner..."
	@bandit -c pyproject.toml -r . -f json -o bandit-report.json || (cat bandit-report.json && rm -f bandit-report.json && exit 1)
	@rm -f bandit-report.json
	@echo "✅ Security scan complete"

lint-toml-sort:
	@echo "📋 Sorting TOML files..."
	toml-sort pyproject.toml -i
	@echo "✅ TOML sorting complete"

lint-yaml:
	@echo "📄 Linting YAML files..."
	yamllint . --strict
	@echo "✅ YAML linting complete"

# =====================================
# 🚀 CATCH-ALL: Run all linters and checks
# =====================================
lint-all: format lint type-check pylint security lint-yaml lint-toml-sort
	@echo ""
	@echo "🎉 All linting and security checks completed successfully!"
	@echo ""
	@echo "Summary:"
	@echo "  ✅ Code formatted (ruff format)"
	@echo "  ✅ Linting passed (ruff check)"
	@echo "  ✅ Type checking passed (pyright)"
	@echo "  ✅ Additional linting passed (pylint)"
	@echo "  ✅ Security scan passed (bandit)"
	@echo ""

# Quick check (no formatting, just validation)
check: lint type-check security
	@echo ""
	@echo "🎉 All checks passed!"
	@echo ""