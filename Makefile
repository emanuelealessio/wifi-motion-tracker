PYTHON := python3
PIP    := pip3

.PHONY: install install-dev test test-cov lint fmt typecheck clean demo run live

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev]"
	$(PIP) install -r requirements-dev.txt

test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=wifi_tracker --cov-report=html --cov-report=term-missing

lint:
	black --check wifi_tracker/ tests/

fmt:
	black wifi_tracker/ tests/

typecheck:
	mypy wifi_tracker/ --ignore-missing-imports

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache htmlcov .mypy_cache
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -delete

# ── Demo targets (no hardware required — uses mock scanner) ────────────────

demo:
	wifi-tracker scan --config config/default.yaml --backend mock --scans 30
	wifi-tracker map  --config config/default.yaml --session last
	wifi-tracker analyze --config config/default.yaml --session last

demo-live:
	wifi-tracker live --config config/default.yaml --backend mock --no-gui

# ── Real hardware targets (require root + active WiFi interface) ───────────

run:
	sudo wifi-tracker scan --config config/default.yaml --scans 60
	wifi-tracker map  --config config/default.yaml --session last

live:
	sudo wifi-tracker live --config config/default.yaml
