.PHONY: install dev test lint fmt clean fetch backtest demo \
        paper-run paper-tail paper-stop paper-snapshot \
        notebooks docker-up docker-down

# Prefer the local venv if it exists; fall back to whatever's on PATH.
ALGO := $(shell test -x .venv/bin/algotrade && echo .venv/bin/algotrade || echo algotrade)
PY   := $(shell test -x .venv/bin/python    && echo .venv/bin/python    || echo python)

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

fmt:
	ruff format src tests
	ruff check --fix src tests

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -name __pycache__ -type d -exec rm -rf {} +

# ---------- one-click demo ----------
demo:
	@echo "fetching BTC-USD daily bars..."
	@$(ALGO) fetch --source yahoo --symbol BTC-USD --start 2023-01-01 || true
	@echo ""
	@echo "running momentum backtest..."
	@$(ALGO) backtest --symbol BTC-USD --strategy momentum --capital 10000
	@echo ""
	@echo "rendering tearsheet..."
	@$(ALGO) tearsheet --run latest
	@echo ""
	@echo "opening tearsheet..."
	@if command -v open >/dev/null 2>&1; then open runs/latest/tearsheet.html; \
	 elif command -v xdg-open >/dev/null 2>&1; then xdg-open runs/latest/tearsheet.html; \
	 else echo "→ open runs/latest/tearsheet.html in your browser"; fi

# ---------- notebooks ----------
notebooks:
	@for nb in notebooks/01_overfitting.py notebooks/02_costs_matter.py notebooks/03_regime_conditional.py; do \
	  echo "running $$nb"; $(PY) $$nb || exit 1; \
	done

# ---------- live paper trading plumbing ----------
SYMBOL    ?= BTCUSDT
STRATEGY  ?= momentum
INTERVAL  ?= 1m
CAPITAL   ?= 10000
MAX_DD    ?= 0.10

paper-run:
	@echo "starting paper trader: $(STRATEGY) on $(SYMBOL) $(INTERVAL)"
	@nohup $(ALGO) paper-trade \
	  --symbol $(SYMBOL) --strategy $(STRATEGY) --interval $(INTERVAL) \
	  --capital $(CAPITAL) --max-dd $(MAX_DD) \
	  >> paper.log 2>&1 & echo $$! > paper.pid
	@echo "pid: $$(cat paper.pid)  log: paper.log  stop: make paper-stop"

paper-tail:
	@tail -f paper.log

paper-stop:
	@[ -f paper.pid ] && kill $$(cat paper.pid) && rm paper.pid && echo "stopped" || echo "no paper.pid"

paper-snapshot:
	@latest=$$(ls -1t runs/ | grep -v "^latest$$" | head -1); \
	  echo "snapshotting run $$latest"; \
	  $(ALGO) tearsheet --run $$latest; \
	  mkdir -p docs/assets; \
	  cp runs/$$latest/tearsheet.html docs/assets/latest_tearsheet.html; \
	  cp runs/$$latest/equity.csv docs/assets/latest_equity.csv 2>/dev/null || true; \
	  echo "wrote docs/assets/latest_tearsheet.html"

# ---------- docker stack ----------
docker-up:
	docker compose up -d

docker-down:
	docker compose down

# ---------- legacy shortcuts ----------
fetch:
	$(ALGO) fetch --source yahoo --symbol BTC-USD --start 2023-01-01

backtest:
	$(ALGO) backtest --symbol BTC-USD --strategy momentum --capital 10000
