PY := .venv/bin/python -I

.PHONY: setup data run eval test

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt
	ollama pull nomic-embed-text

# Download SQuAD, chunk, embed (about 90 min on a laptop CPU, resume-safe), build the test sets.
data:
	$(PY) src/data.py
	$(PY) src/embed.py
	$(PY) src/acl.py

# Run every method on every question and selectivity (about 2 min).
run:
	$(PY) src/run.py

# Score, paired tests, filter cost, lost cases and charts.
eval:
	$(PY) src/evaluate.py
	$(PY) src/filter_cost.py
	$(PY) src/failures.py
	$(PY) src/charts.py

test:
	.venv/bin/pytest -q
