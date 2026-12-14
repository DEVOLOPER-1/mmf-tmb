.PHONY: help sync check fmt edit batch clean test

help:
	@echo "sync    install dependencies into .venv"
	@echo "check   static check the notebooks (compile + marimo check)"
	@echo "fmt     format with ruff"
	@echo "test    run the unit tests"
	@echo "edit    open the tiling notebook"
	@echo "batch   headless run with configs/hpc.json"

sync:
	uv sync --extra dicom --extra drive --extra dev --extra proposed --extra elf

check:
	@ruff check mmf_tmb/nic mmf_tmb/proposed mmf_tmb/elf_features scripts/embed_elf.py scripts/extract_elf_tile_features.py scripts/elf_h5_to_npy.py scripts/upload_proposed.py scripts/assemble_hovernet.py tests/test_nic_optimizers.py tests/test_proposed_*.py tests/test_elf_features.py tests/test_embed_elf.py
	@for f in notebooks/*.py notebooks/benchmarking/Proposed_ELF_NIC/*.py; do \
		python3 -m py_compile "$$f" || exit 1; \
		marimo check "$$f" || exit 1; \
		echo "ok $$f"; \
	done

test:
	pytest tests/ -q

fmt:
	ruff format notebooks/ && ruff check --fix notebooks/

edit:
	marimo edit notebooks/01_wsi_tiling.py

batch:
	UTERUS_CONFIG=configs/hpc.json marimo export html notebooks/01_wsi_tiling.py -o run.html

clean:
	rm -rf __pycache__ notebooks/__pycache__ .ruff_cache run.html
