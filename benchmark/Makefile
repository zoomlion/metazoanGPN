# Ordered entry points for the benchmark pipeline.
#
#   make -C benchmark            # show help
#   make -C benchmark all        # 01..08 (numeric order; see scripts/ prefix)
#   make -C benchmark score DATASET=gnomad_balanced
#
# Override the interpreter if needed: make -C benchmark PY=/path/to/python intervals
PY ?= ../.venv/bin/python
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
	@echo "  all        01..05 + sanity + figure"

all: intervals fetch filter score evaluate sanity figure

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
