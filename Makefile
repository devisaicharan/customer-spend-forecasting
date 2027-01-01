.PHONY: install pipeline notebooks-eda notebooks-model test clean help

help:           ## list commands
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/ -/'

install:        ## install dependencies
	pip install -r requirements.txt

pipeline:       ## raw Excel -> splits, model, metrics, forecast (no notebooks needed)
	python scripts/run_pipeline.py

notebooks-eda:  ## re-run notebooks 01-05 (data understanding -> business analytics)
	cd notebooks && for n in 01 02 03 04 05; do jupyter nbconvert --to notebook --execute --inplace $${n}_*.ipynb; done

notebooks-model: ## re-run notebooks 06-09 (modelling)
	cd notebooks && for n in 06 07 08 09; do jupyter nbconvert --to notebook --execute --inplace $${n}_*.ipynb; done

test:           ## run the test suite (leakage, cleaning, models, end-to-end reproduction)
	python -m pytest -q

clean:          ## remove regenerated data and caches
	rm -rf data/interim/*.csv data/processed/*.csv .pytest_cache src/retail_spend/__pycache__ tests/__pycache__
