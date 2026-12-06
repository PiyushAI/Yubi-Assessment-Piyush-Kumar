IMAGE ?= yubi-p2

.PHONY: run test run-local test-local ui-local

# ONE COMMAND: build the pinned image and run the whole pipeline (artifacts land in ./results)
run:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/results:/app/results" $(IMAGE)

# invariant + edge-case + adversarial test-suite inside the same image
test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m unittest discover -s tests -t . -v

# no-Docker equivalents (need numpy / scikit-learn from requirements.lock.txt)
run-local:
	PYTHONPATH=src python -m illiquid.cli run --seed 7 --out results

test-local:
	PYTHONPATH=src python -m unittest discover -s tests -t . -v

# interactive Streamlit fixed-income desk workbench (needs requirements-ui.lock.txt)
ui-local:
	PYTHONPATH=src streamlit run src/illiquid/app.py
