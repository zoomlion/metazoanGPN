# Ordered entry points for the benchmark pipeline.
#
#   make -C benchmark                     # show help (CLADE defaults to Gnathostomata)
#   make -C benchmark CLADE=<clade> all   # 01..06 + sanity + figure in execution order
#   make -C benchmark score DATASET=gnomad_balanced
#
# All artifacts are namespaced per clade (data/interim/<clade>,
# data/processed/<clade>, results/<clade>); select the clade with CLADE=<name>
# (exported to the scripts as GPN_CLADE).
#
# Override the interpreter if needed: make -C benchmark PY=/path/to/python intervals
PY ?= ../.venv/bin/python
CLADE ?= Gnathostomata
export GPN_CLADE := $(CLADE)
DATASET ?=
DATASET_ARG = $(if $(DATASET),--dataset $(DATASET),)

.DEFAULT_GOAL := help
.PHONY: help all intervals fetch filter score evaluate compare sanity figure nucdep

help:
	@echo "targets (scripts are numbered 01..09 in execution order):"
	@echo "  intervals  build CNE intervals/positions from the MSA zarr"
	@echo "  fetch      download + verify benchmark datasets"
	@echo "  filter     keep variants inside stored CNE coverage"
	@echo "  score      score variants with the trained model (DATASET=<name> optional)"
	@echo "  evaluate   compute AUROC/AUPRC and baselines (DATASET=<name> optional)"
	@echo "  compare    head-to-head with official GPN-Star scores"
	@echo "  sanity     self-consistency and negative controls"
	@echo "  figure     assemble the benchmark summary figure"
	@echo "  nucdep     local nucleotide-dependency (Jacobian) analysis"
	@echo "  all        01..06 + sanity + figure"
	@echo ""
	@echo "CLADE=<clade>  clade to benchmark (default: Gnathostomata);"
	@echo "               outputs go under data/*/<clade> and results/<clade>/."

all: intervals fetch filter score evaluate compare sanity figure

intervals:
	$(PY) scripts/01_make_cne_intervals.py

fetch:
	$(PY) scripts/02_fetch_benchmark_data.py

filter:
	$(PY) scripts/03_filter_variants_to_cne.py

score:
	$(PY) scripts/04_run_vep_scoring.py $(DATASET_ARG)

evaluate:
	$(PY) scripts/05_evaluate_metrics.py $(DATASET_ARG)

compare:
	$(PY) scripts/06_compare_with_official.py

sanity:
	$(PY) scripts/07_run_sanity_checks.py

figure:
	$(PY) scripts/08_plot_benchmark_summary.py

nucdep:
	$(PY) scripts/09_analyze_nucleotide_dependency.py
