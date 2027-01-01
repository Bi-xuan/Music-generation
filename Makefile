PYTHON ?= python
SOURCE ?= ../FinalProject/Dataset/mp3songs
export PYTHONPATH := $(CURDIR)/.deps:$(PYTHONPATH)
export MPLCONFIGDIR := $(CURDIR)/tmp/mpl

.PHONY: test prepare train verify samples figures report reproduce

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

figures:
	$(PYTHON) figures.py

report:
	mkdir -p tmp/pdfs output/pdf
	cd report && pdflatex -halt-on-error -interaction=batchmode -output-directory=../tmp/pdfs main.tex
	cd report && pdflatex -halt-on-error -interaction=batchmode -output-directory=../tmp/pdfs main.tex
	cp tmp/pdfs/main.pdf output/pdf/music-generation.pdf

reproduce:
	$(MAKE) test
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) verify
	$(MAKE) samples
	$(MAKE) figures
	$(MAKE) report
