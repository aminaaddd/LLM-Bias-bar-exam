PYTHON ?= python
FOLDER ?= llm_fairness

.PHONY: results install

results:
	$(PYTHON) make_results.py $(FOLDER)

install:
	$(PYTHON) -m pip install -r requirements.txt
