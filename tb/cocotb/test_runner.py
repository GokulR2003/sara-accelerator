"""pytest entry point that builds and runs every cocotb testbench.

This replaces the cocotb Makefile flow. `make` is not available on Windows and
adding it is one more fragile dependency, whereas cocotb's Python runner is
cross-platform by construction. One `pytest` invocation now runs the golden
model and the full RTL regression together.

Run everything:      pytest -v
Run one DUT:         pytest -v -k mult_brick
Skip the slow one:   pytest -v -m "not slow"
"""
import os
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
from cocotb.runner import get_runner

ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "rtl"
TBRTL = ROOT / "tb" / "rtl"
HERE = Path(__file__).resolve().parent

PRIMITIVES = [
    RTL / "primitives" / "mult_brick.v",
    RTL / "primitives" / "sat_add.v",
    RTL / "primitives" / "clock_gate.v",
]

# USE_ICG must be 0 for every simulation build: USE_ICG=1 instantiates the
# SKY130 clock-gate cell, which Icarus has no library for. Real ICG behaviour
# is confirmed at synthesis time instead.
DUTS = {
    "mult_brick": dict(
        sources=[RTL / "primitives" / "mult_brick.v"],
        toplevel="mult_brick",
        module="test_mult_brick",
        parameters={},
    ),
    "sat_add": dict(
        sources=[RTL / "primitives" / "sat_add.v"],
        toplevel="sat_add",
        module="test_sat_add",
        parameters={},
    ),
    "mac_precision": dict(
        sources=PRIMITIVES + [RTL / "mac" / "mac_precision.v"],
        toplevel="mac_precision",
        module="test_mac_precision",
        parameters={"USE_ICG": 0},
    ),
    "pe": dict(
        sources=PRIMITIVES + [RTL / "mac" / "mac_precision.v", RTL / "pe" / "pe.v"],
        toplevel="pe",
        module="test_pe",
        parameters={"USE_ICG": 0},
    ),
    # The harness hardcodes USE_ICG(0) in both PE instances, so no override.
    "pe_equiv": dict(
        sources=PRIMITIVES
        + [RTL / "mac" / "mac_precision.v", RTL / "pe" / "pe.v",
           TBRTL / "pe_equiv_harness.v"],
        toplevel="pe_equiv_harness",
        module="test_pe_equiv",
        parameters={},
    ),
}


def _check_results(results_xml):
    """Raise with a useful message if any cocotb test failed.

    cocotb's runner reports pass/fail through a JUnit XML file rather than an
    exit code, so a silent failure here would look like a passing build.
    """
    if results_xml is None or not Path(results_xml).exists():
        pytest.fail(f"cocotb produced no results file at {results_xml}")

    tree = ElementTree.parse(results_xml)
    failures = []
    for testcase in tree.iter("testcase"):
        for bad in list(testcase.iter("failure")) + list(testcase.iter("error")):
            name = f"{testcase.get('classname')}.{testcase.get('name')}"
            failures.append(f"{name}: {bad.get('message', '')}")

    if failures:
        pytest.fail("cocotb failures:\n" + "\n".join(failures), pytrace=False)


def _missing_sources(sources):
    return [str(s) for s in sources if not s.exists()]


@pytest.mark.parametrize("name", list(DUTS))
def test_dut(name):
    """Build and simulate one DUT, then assert cocotb reported no failures."""
    cfg = DUTS[name]

    missing = _missing_sources(cfg["sources"])
    if missing:
        pytest.skip(f"RTL not written yet: {', '.join(missing)}")

    # The testbenches import golden.mac_model, so the repo root must be
    # importable inside the simulator's Python process.
    env_path = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT), str(HERE), env_path) if p
    )

    runner = get_runner("icarus")
    runner.build(
        verilog_sources=[str(s) for s in cfg["sources"]],
        hdl_toplevel=cfg["toplevel"],
        parameters=cfg["parameters"],
        build_dir=HERE / "sim_build" / name,
        always=True,
    )
    results_xml = runner.test(
        hdl_toplevel=cfg["toplevel"],
        test_module=cfg["module"],
        test_dir=str(HERE),
        build_dir=HERE / "sim_build" / name,
        results_xml=str(HERE / "sim_build" / name / "results.xml"),
    )
    _check_results(results_xml)
