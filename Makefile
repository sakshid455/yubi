PYTHON ?= python
PYTHONPATH := src

.PHONY: run test test-full bench lint docker

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bondengine

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest

test-full:
	PYTHONPATH=$(PYTHONPATH) BONDENGINE_PARITY_N=50000 BONDENGINE_YIELD_ROUND_TRIP_N=10000 BONDENGINE_HYPOTHESIS_MAX_EXAMPLES=500 $(PYTHON) -m pytest

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bench

lint:
	$(PYTHON) -m ruff check src tests bench

docker:
	docker build -t bondengine:latest .
	docker run --rm --network none bondengine:latest
