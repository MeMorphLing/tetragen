PY := python

.PHONY: help setup task0 guard a b c d checks report app smoke lint all clean-smoke

help:
	@echo "setup   install the project (editable) + dev tools"
	@echo "task0   run the unchanged starter check (Task 0)"
	@echo "a b c d train / evaluate one part (each runs the import guard first)"
	@echo "checks  correctness checks of Section 3.6 -> results/checks.txt"
	@echo "report  Tables 1-5 -> results/tables.md, analysis evidence"
	@echo "app     launch the Gradio app (APP_ARGS=--share for a public link)"
	@echo "smoke   end-to-end test on synthetic data (CPU, no downloads)"
	@echo "all     task0 a b c d checks report"

setup:
	pip install -e ".[dev]"

task0:
	mkdir -p results/figures
	cd starter && $(PY) check_starter.py | tee ../results/task0_output.txt
	cp starter/results/eurosat_examples.png starter/results/uhat_examples.png results/figures/

guard:
	$(PY) -m common.guard

a: guard
	$(PY) -m part_a_mae.pretrain
	$(PY) -m part_a_mae.reconstruct
	$(PY) -m part_a_mae.classifier

b: guard
	$(PY) -m part_b_vae.train
	$(PY) -m part_b_vae.visualize

c: guard
	$(PY) -m part_c_diffusion.train
	$(PY) -m part_c_diffusion.sample
	$(PY) -m part_c_diffusion.blind_test make

d: guard
	$(PY) -m part_d_rag.embed
	$(PY) -m part_d_rag.eval_retrieval
	$(PY) -m part_d_rag.generate
	$(PY) -m part_d_rag.eval_generation
	$(PY) -m part_d_rag.qualitative
	$(PY) -m part_d_rag.human_review make

checks:
	{ $(PY) -m common.guard && for p in part_a_mae part_b_vae part_c_diffusion part_d_rag; do $(PY) -m $$p.checks || exit 1; done; } 2>&1 | grep -v -i warning | tee results/checks.txt

report:
	$(PY) -m common.report

app:
	$(PY) -m app.app $(APP_ARGS)

smoke:
	A04_SMOKE=1 $(PY) -m tests.smoke

lint:
	ruff check . && ruff format --check .

all: task0 a b c d checks report

clean-smoke:
	rm -rf .smoke
