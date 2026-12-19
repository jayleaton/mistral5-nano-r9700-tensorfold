# Local lifecycle & CPU verification targets (make check* never touches GPUs).
KIT_DIR ?= ../tensorfold-recipe-kit
RUFF ?= $(shell command -v ruff >/dev/null 2>&1 && echo ruff || echo uvx ruff@0.17.6)
PYTEST ?= $(shell command -v pytest >/dev/null 2>&1 && echo pytest || echo uvx pytest)
SHELL_SCRIPTS := fetch.sh setup.sh run.sh scripts/check-public.sh scripts/serve-r9700x2.sh bench/run_betterbench.sh bench/run_coding_acceptance.sh
PYTHONPATH_KIT := $(KIT_DIR)/kit:$(KIT_DIR)/testkit/src

.PHONY: fetch setup start stop status logs bench-acceptance check check-full lint shell hygiene test kit-check

fetch:
	./fetch.sh

setup:
	./setup.sh

start:
	./run.sh start

stop:
	./run.sh stop

status:
	./run.sh status

logs:
	./run.sh logs -f

bench-acceptance:
	PYTHONPATH=$(PYTHONPATH_KIT) ./bench/run_coding_acceptance.sh

check: hygiene lint shell test

check-full: check kit-check

hygiene:
	./scripts/check-public.sh

lint:
	$(RUFF) check .
	$(RUFF) format --check .

shell:
	shellcheck $(SHELL_SCRIPTS)

test:
	PYTHONPATH=$(PYTHONPATH_KIT) $(PYTEST) -q

kit-check:
	PYTHONPATH=$(PYTHONPATH_KIT) python3 -m unittest discover -s recipes/r9700-x2/tests
	# Remove --allow-pending-acceptance once live results/coding-acceptance.json is committed.
	PYTHONPATH=$(PYTHONPATH_KIT) $(KIT_DIR)/bin/recipe publish-check --allow-pending-acceptance .
	@if git rev-parse --verify HEAD >/dev/null 2>&1; then \
		./scripts/check-public.sh --history; \
	fi
