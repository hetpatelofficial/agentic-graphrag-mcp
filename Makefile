.PHONY: install test lint demo eval serve

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests eval

demo:
	graphrag index examples/northwind
	graphrag ask "Who approved the supplier of the battery packs used in Project Kestrel?" --trace
	graphrag ask "What happened after the battery overheating incident?"
	graphrag ask "Give me an overview of the main themes"

eval:
	python eval/run_eval.py 2

serve:
	graphrag serve
