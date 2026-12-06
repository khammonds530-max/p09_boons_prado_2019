"""Tests for the LaTeX report and the generated inputs it reads.

The unit tests run in CI. The consistency checks read the files written by
``doit report_tables update`` and skip when they are missing.
"""

import re
from pathlib import Path

import pandas as pd
import pytest

import report_tables as rt

REPORT = Path(__file__).resolve().parents[1] / "reports" / "basis_momentum_report.tex"


def test_tex_escape_handles_special_characters():
    assert rt.tex_escape("S&P 50% #1 a_b") == r"S\&P 50\% \#1 a\_b"


def test_tabular_has_one_row_per_input_row():
    text = rt.tabular(["A", "B"], [["1", "2"], ["3", "4"]], "lr")
    assert text.count(r"\\") == 3  # header and two rows
    assert text.startswith(r"\begin{tabular}{lr}") and r"\bottomrule" in text


def test_overview_table_annualizes_monthly_means():
    overview = pd.DataFrame({
        "Commodity": ["Corn"], "Exchange": ["CBOT"], "Sample Start": ["1973-01"],
        "Months": [494], "Mean Nearby Return (%)": [0.5], "Mean Spreading Return (%)": [-0.1],
    })
    row = next(line for line in rt.overview_table(overview).splitlines() if line.startswith("Corn"))
    assert "6.00" in row and "-1.20" in row


def defined_macros(path):
    """Macro names defined with newcommand in a generated file."""
    return set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", path.read_text()))


def test_every_report_macro_is_generated():
    """Each \\Rpt and \\Update macro the report uses is defined by the pipeline."""
    macros = rt.REPORT_DIR / "report_macros.tex"
    update = rt.OUTPUT_DIR / "update" / "update_macros.tex"
    if not (macros.exists() and update.exists()):
        pytest.skip("Run `doit report_tables update` first")
    used = set(re.findall(r"\\((?:Rpt|Update)[A-Za-z]+)", REPORT.read_text()))
    missing = used - defined_macros(macros) - defined_macros(update)
    assert not missing, f"Undefined in the generated macros: {sorted(missing)}"


def test_every_input_and_figure_the_report_reads_exists():
    """Every generated table and figure the report includes has been built."""
    macros = rt.REPORT_DIR / "report_macros.tex"
    if not macros.exists():
        pytest.skip("Run `doit` first")
    text = REPORT.read_text()
    paths = re.findall(r"\\(?:input|includegraphics(?:\[[^\]]*\])?)\{\\PathToOutput/([^}]+)\}", text)
    assert paths, "the report includes no generated files"
    missing = [p for p in paths if not (rt.OUTPUT_DIR / p).exists()]
    assert not missing, f"Not built: {missing}"


SECTIONS = [REPORT.parent / "table2_table9_section.tex", REPORT.parent / "table4_table5_section.tex"]
EXHIBIT_MACRO = re.compile(r"\\((?:TabTwo|TabNine|TabFive|Paper|Comp)[A-Za-z]+)")
MACRO_SOURCES = ["run_table2.py", "run_table9.py", "run_table5.py", "report_tables.py"]


def section_macros():
    """Every exhibit macro the two replication section files cite."""
    return set().union(*(EXHIBIT_MACRO.findall(path.read_text()) for path in SECTIONS))


def test_sections_only_cite_macros_the_code_generates():
    """Every statistic in the replication sections comes from code, not by hand."""
    source = "".join((Path(__file__).parent / name).read_text() for name in MACRO_SOURCES)
    generated = set(re.findall(r'"((?:TabTwo|TabNine|TabFive|Paper|Comp)[A-Za-z]+)"', source))
    used = section_macros()
    assert used, "the sections cite no generated macros"
    assert used <= generated, f"undefined in code: {sorted(used - generated)}"


def test_section_macros_are_complete_when_outputs_exist():
    """After doit, every cited macro is defined, and none is empty or NaN."""
    files = [rt.OUTPUT_DIR / "table2" / "table2_macros.tex", rt.OUTPUT_DIR / "table9" / "table9_macros.tex",
             rt.OUTPUT_DIR / "table5" / "table5_macros.tex", rt.REPORT_DIR / "report_macros.tex"]
    if not all(path.exists() for path in files):
        pytest.skip("Run `doit table2 table5 table9 report_tables` first")
    defined = {}
    for path in files:
        defined.update(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", path.read_text()))
    used = section_macros()
    assert used <= set(defined), f"missing: {sorted(used - set(defined))}"
    assert not [k for k in used if not defined[k] or "nan" in defined[k].lower()]
