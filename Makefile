PYTHON ?= python
FAD_PYTHON ?= $(PYTHON)
SOURCE ?= ../FinalProject/Dataset/mp3songs
export PYTHONPATH := $(CURDIR)/.deps:$(PYTHONPATH)
export MPLCONFIGDIR := $(CURDIR)/tmp/mpl

.PHONY: test prepare train verify samples long-samples evaluate fad figures reproduce

test:
	$(PYTHON) -m unittest discover -s tests -v

prepare:
	$(PYTHON) prepare.py --source "$(SOURCE)"

train:
	$(PYTHON) train.py

verify:
	$(PYTHON) verify.py

samples:
	$(PYTHON) generate.py runs/baseline_7.pt --out runs/baseline.wav
	$(PYTHON) generate.py runs/attention_7.pt --out runs/attention.wav

long-samples:
	$(PYTHON) long_samples.py

evaluate:
	$(PYTHON) evaluate.py
	$(PYTHON) coherence_figure.py

fad:
	$(FAD_PYTHON) fad.py

figures:
	$(PYTHON) figures.py

reproduce:
	$(MAKE) test
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) samples
	$(MAKE) long-samples
	$(MAKE) evaluate
	$(MAKE) figures
