PYTHON ?= python
PYTHONPATH := src

.PHONY: run test bench lint docker

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bondengine

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bench

lint:
	$(PYTHON) -m ruff check src tests bench

docker:
	docker build -t bondengine:latest .
	docker run --rm --network none bondengine:latest
