PYTHON := ./.venv/Scripts/python.exe
TESTS  := mult_brick sat_add mac_precision pe pe_equiv

.PHONY: lint test regress golden clean $(addprefix test-,$(TESTS))

lint:
	bash scripts/lint.sh

golden:
	$(PYTHON) -m pytest golden/ -v

$(addprefix test-,$(TESTS)): test-%:
	$(MAKE) -C tb/cocotb TEST=$*

test: $(addprefix test-,$(TESTS))

regress: lint golden test

clean:
	rm -rf tb/cocotb/sim_build tb/cocotb/results.xml
	find . -name __pycache__ -type d -exec rm -rf {} +
