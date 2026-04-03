PYTHON=python3

expressivity:
	$(PYTHON) -m experiments.exp_expressivity

adversarial:
	$(PYTHON) -m experiments.exp_adversarial

geometry:
	$(PYTHON) -m experiments.exp_geometry_embeddings

all: expressivity adversarial geometry

install:
	pip install -e . --break-system-packages
	$(PYTHON) -m pip install transformers torch scikit-learn umap-learn

clean:
	rm -f figures/*.png

.PHONY: expressivity adversarial geometry all install clean
