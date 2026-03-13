ROOT := ../..

.PHONY: build run plot all

build:
	cmake --build $(ROOT)/build --target test_fp128_operator_automaton

run:
	$(ROOT)/build/test_fp128_operator_automaton --samples 25000 --out-dir $(ROOT)/build/automata

plot:
	$(ROOT)/.venv/bin/python $(ROOT)/tests/automata/plot_fp128_operator_automaton.py --input-dir $(ROOT)/build/automata --output-dir $(ROOT)/tmp/automata

all: build run plot
