"""Keep pytest from collecting the cocotb testbenches directly.

Those modules define async @cocotb.test() coroutines that take a `dut` handle
and are only meaningful inside a running simulator. Collecting them as ordinary
pytest tests would error immediately.

test_runner.py is the pytest-visible entry point: it builds each design and
launches the corresponding testbench inside Icarus.
"""
import os

_HERE = os.path.dirname(__file__)

collect_ignore = [
    name
    for name in os.listdir(_HERE)
    if name.startswith("test_") and name.endswith(".py") and name != "test_runner.py"
]
