"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based

"""

#######################################
## Configuration and Helpers for PyDoit
#######################################
## Make sure the src folder is in the path
import sys

sys.path.insert(1, "./src/")

import shutil
from os import environ
from pathlib import Path

from settings import config

DOIT_CONFIG = {
    "backend": "sqlite3",
    "dep_file": "./.doit-db.sqlite",
    "default_tasks": [
        "futures_overview",
        "futures_validation",
        "table1_figure1",
        "table4_table5",
        "table2_table9",
        "replication_tolerance",
        "basis_diagnostic",
        "update",
        "extension",
        "report_tables",
        "compile_latex_docs",
    ],
}

BASE_DIR = config("BASE_DIR")
DATA_DIR = config("DATA_DIR")
MANUAL_DATA_DIR = config("MANUAL_DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")
OS_TYPE = config("OS_TYPE")
USER = config("USER")

## Helpers for handling Jupyter Notebook tasks
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"

# fmt: off
## Helper functions for automatic execution of Jupyter notebooks
def jupyter_execute_notebook(notebook_path):
    return f"jupyter nbconvert --execute --to notebook --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f"jupyter nbconvert --to html --output-dir={output_dir} {notebook_path}"
def jupyter_to_md(notebook_path, output_dir=OUTPUT_DIR):
    """Requires jupytext"""
    return f"jupytext --to markdown --output-dir={output_dir} {notebook_path}"
def jupyter_clear_output(notebook_path):
    """Clear the output of a notebook"""
    return f"jupyter nbconvert --ClearOutputPreprocessor.enabled=True --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
# fmt: on


def mv(from_path, to_path):
    """Move a file to a folder"""
    from_path = Path(from_path)
    to_path = Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    if OS_TYPE == "nix":
        command = f"mv {from_path} {to_path}"
    else:
        command = f"move {from_path} {to_path}"
    return command


def copy_file(origin_path, destination_path, mkdir=True):
    """Create a Python action for copying a file."""

    def _copy_file():
        origin = Path(origin_path)
        dest = Path(destination_path)
        if mkdir:
            dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)

    return _copy_file


##################################
## Begin rest of PyDoit tasks here
##################################


def task_config():
    """Create empty directories for data and output if they don't exist"""
    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR],
        "file_dep": ["./src/settings.py"],
        "clean": [],
    }


def task_futures_pull():
    """Download WRDS futures data or reuse the validated local cache."""
    return {
        "actions": ["python ./src/pull_datastream_futures.py"],
        "uptodate": [False],
        "clean": [],
    }


def task_futures_databento_pull():
    """Download Databento month-end settlements (CME) or reuse the local cache."""
    from datastream_config import (
        DATABENTO_DEFINITIONS_FILE,
        DATABENTO_MANIFEST_FILE,
        DATABENTO_SETTLEMENTS_FILE,
    )

    return {
        "actions": ["python ./src/pull_databento_futures.py"],
        "uptodate": [False],  # downloads only month-ends missing from the manifest
        "targets": [DATABENTO_SETTLEMENTS_FILE, DATABENTO_DEFINITIONS_FILE, DATABENTO_MANIFEST_FILE],
        "clean": [],
    }


def databento_clean_files():
    """The clean Databento file of each CME commodity."""
    from datastream_config import DATABENTO_CLEAN_DIR, clean_path, load_series_map
    from pull_databento_futures import databento_roots

    return [clean_path(t, DATABENTO_CLEAN_DIR)
            for t in databento_roots(load_series_map()).ticker.unique()]


def datastream_clean_files():
    """The clean Datastream file of each commodity."""
    import pandas as pd

    from datastream_config import DATASTREAM_CLEAN_DIR, UNIVERSE_FILE, clean_path

    return [clean_path(t, DATASTREAM_CLEAN_DIR) for t in pd.read_csv(UNIVERSE_FILE).ticker]


def task_futures_databento_clean():
    """Tidy the Databento settlements into the contract-month schema."""
    from datastream_config import (
        DATABENTO_DEFINITIONS_FILE,
        DATABENTO_SETTLEMENTS_FILE,
        SERIES_FILE,
    )

    return {
        "actions": ["python ./src/clean_databento_futures.py"],
        "task_dep": ["futures_databento_pull"],
        "file_dep": ["src/clean_databento_futures.py", "src/pull_databento_futures.py",
                     "src/clean_datastream_futures.py", "src/datastream_config.py",
                     SERIES_FILE, DATABENTO_SETTLEMENTS_FILE, DATABENTO_DEFINITIONS_FILE],
        "targets": databento_clean_files(),
        "clean": True,
    }


def task_futures_combine():
    """Datastream through its last complete month, then Databento for CME commodities."""
    import pandas as pd

    from datastream_config import SOURCES_FILE, UNIVERSE_FILE, clean_path

    return {
        "actions": ["python ./src/combine_futures_sources.py"],
        "task_dep": ["futures_clean", "futures_databento_clean"],
        "file_dep": ["src/combine_futures_sources.py", "src/datastream_config.py", UNIVERSE_FILE]
                    + datastream_clean_files() + databento_clean_files(),
        "targets": [clean_path(t) for t in pd.read_csv(UNIVERSE_FILE).ticker] + [SOURCES_FILE],
        "clean": True,
    }


def task_futures_validation():
    """Reconcile Datastream with Databento on their overlap (the data validation)."""
    validation = OUTPUT_DIR / "validation"
    return {
        "actions": ["python ./src/validate_databento.py"],
        "task_dep": ["futures_clean", "futures_databento_clean"],
        "file_dep": ["src/validate_databento.py", "src/build_futures_dataset.py",
                     "src/build_futures_panel.py", "src/build_futures_returns.py",
                     "src/datastream_config.py"]
                    + datastream_clean_files() + databento_clean_files(),
        "targets": [validation / n for n in ["databento_validation.csv",
                                             "databento_exceptions.csv",
                                             "databento_validation.png", "results.md"]],
        "clean": True,
    }


def task_futures_clean():
    """Splice and tidy the pulled Datastream series into one file per commodity."""

    from datastream_config import (
        COVERAGE_FILE,
        MANIFEST_FILE,
        SERIES_FILE,
        UNIVERSE_FILE,
        load_series_map,
        raw_path,
    )

    series = load_series_map()
    return {
        "actions": ["python ./src/clean_datastream_futures.py"],
        "task_dep": ["futures_pull"],
        "file_dep": ["src/clean_datastream_futures.py", "src/datastream_config.py",
                     SERIES_FILE, UNIVERSE_FILE, MANIFEST_FILE]
                    + [raw_path(sid) for sid in series.loc[series.role.eq("use"), "series_id"]],
        "targets": datastream_clean_files() + [COVERAGE_FILE],
        "clean": [],
    }


def clean_futures_files():
    """The clean per-commodity files and the manifest, as file_dep for analysis tasks."""
    import pandas as pd

    from datastream_config import MANIFEST_FILE, UNIVERSE_FILE, clean_path

    return [clean_path(t) for t in pd.read_csv(UNIVERSE_FILE).ticker] + [MANIFEST_FILE]


def task_futures_dataset():
    """Build shared monthly futures panel, returns and signals."""
    from datastream_config import PANEL_FILE, RETURNS_FILE, SIGNALS_FILE, UNIVERSE_FILE

    return {
        "actions": ["python ./src/build_futures_dataset.py"],
        "task_dep": ["futures_combine"],
        "file_dep": ["src/build_futures_dataset.py", "src/build_futures_panel.py",
                     "src/build_futures_returns.py", "src/build_futures_signals.py",
                     "src/datastream_config.py", UNIVERSE_FILE] + clean_futures_files(),
        "targets": [PANEL_FILE, RETURNS_FILE, SIGNALS_FILE],
        "clean": True,
    }


def task_futures_overview():
    """Commodity overview table and data-coverage plot."""
    from datastream_config import RETURNS_FILE, SIGNALS_FILE

    return {
        "actions": ["python ./src/build_commodity_overview.py",
                    "python ./src/plot_futures_coverage.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": ["src/build_commodity_overview.py", "src/plot_futures_coverage.py",
                     "src/settings.py", RETURNS_FILE, SIGNALS_FILE],
        "targets": [OUTPUT_DIR / "commodity_overview.csv",
                    OUTPUT_DIR / "futures_data_coverage.png"],
        "clean": True,
    }

def task_table1_figure1():
    """Build Table 1 and Figure 1 from shared futures data."""
    from datastream_config import PANEL_FILE, RETURNS_FILE

    table1_output = OUTPUT_DIR / "table1_figure1"

    return {
        "actions": ["python ./src/table1_figure1.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [
            "src/table1_figure1.py",
            "src/table4_table5.py",
            "src/table4_table5_config.py",
            "src/datastream_config.py",
            "src/settings.py",
            PANEL_FILE,
            RETURNS_FILE,
        ],
        "targets": [
            table1_output / name for name in [
                "monthly_portfolio_returns.csv",
                "table1_memberships.csv",
                "table1_statistics.csv",
                "table1.csv",
                "table1.html",
                "table1.tex",
                "high4_low4.csv",
                "figure1_all_historical.png",
            ]
        ],
        "clean": True,
    }


def task_table4_table5():
    """Build Tables 4/5, diagnostics, monthly portfolios and paper comparisons."""
    from datastream_config import PANEL_FILE, RETURNS_FILE
    from run_table4_table5 import main
    from table4_table5_config import DATA_DIR as T45_DATA
    from table4_table5_config import OUTPUT_DIR as T45_OUTPUT
    from table4_table5_config import UNIVERSE_FILE

    return {
        "actions": [main],
        "task_dep": ["futures_dataset"],
        "file_dep": [
                "src/run_table4_table5.py",
                "src/table4_table5.py",
                "src/table4_table5_config.py",
                "src/build_futures_signals.py",
                "src/datastream_config.py",
                "src/settings.py",
                UNIVERSE_FILE,
                PANEL_FILE,
                RETURNS_FILE,
            ] + clean_futures_files(),
        "targets": [T45_OUTPUT / f"table{n}.{ext}" for n in [4, 5] for ext in ["csv", "tex", "html", "png"]]
                   + [T45_OUTPUT / name for name in [
                       "run_manifest.json", "paper_comparison.csv", "table4_main_statistics.csv",
                       "table5_statistics.csv", "results.md", "results_macros.tex",
                       "coverage_diagnostics.csv", "roll_event_diagnostics.csv",
                       "decomposition_identity_audit.csv", "table4_statistics.csv",
                       "table4_monthly.csv", "table5_monthly.csv",
                       "table4_memberships.csv", "table5_memberships.csv"]]
                   + [T45_DATA / f"{name}.parquet" for name in ["panel", "returns", "signals", "components"]],
        "clean": [],
    }


def task_basis_diagnostic():
    """Diagnostic: which commodities drive basis's power for spreading returns."""
    from datastream_config import PANEL_FILE, RETURNS_FILE, UNIVERSE_FILE

    out = OUTPUT_DIR / "replication"
    return {
        "actions": ["python ./src/basis_spreading_diagnostic.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": ["src/basis_spreading_diagnostic.py", "src/extension_analysis.py",
                     "src/table1_figure1.py", "src/table4_table5.py", UNIVERSE_FILE,
                     PANEL_FILE, RETURNS_FILE] + clean_futures_files(),
        "targets": [out / "basis_spreading_diagnostic.csv", out / "basis_spreading_diagnostic.tex"],
        "clean": True,
    }


def task_update():
    """The update: Table 1 sorts after the paper's sample and after publication."""
    update = OUTPUT_DIR / "update"
    return {
        "actions": ["python ./src/run_update.py"],
        "task_dep": ["table1_figure1"],
        "file_dep": ["src/run_update.py", "src/table4_table5.py", "src/settings.py",
                     OUTPUT_DIR / "table1_figure1" / "monthly_portfolio_returns.csv"],
        "targets": [update / n for n in ["update_table.csv", "update_table.tex",
                                         "update_cumulative.png", "update_macros.tex",
                                         "results.md"]],
        "clean": True,
    }


def task_replication_tolerance():
    """Compare every replicated number with the paper under one stated tolerance."""
    replication = OUTPUT_DIR / "replication"
    return {
        "actions": ["python ./src/replication_tolerance.py"],
        "task_dep": ["table1_figure1", "table4_table5", "table2_table9"],
        "file_dep": [
            "src/replication_tolerance.py",
            "data_manual/paper_table1_post1986.csv",
            OUTPUT_DIR / "table1_figure1" / "table1_statistics.csv",
            OUTPUT_DIR / "table2_table9" / "paper_comparison.csv",
            OUTPUT_DIR / "table4_table5" / "paper_comparison.csv",
        ],
        "targets": [replication / n for n in ["tolerance_table.csv", "tolerance_table.tex",
                                              "results.md"]],
        "clean": True,
    }


def task_extension():
    """Build Basis-Momentum Monitor (the extension): monitor, trading costs, robustness, case studies."""
    from datastream_config import PANEL_FILE, RETURNS_FILE, UNIVERSE_FILE

    names = [
        "monitor_current_positions.csv", "monitor_tracking.csv", "monitor_rolling.csv",
        "monitor_long_short.csv", "monitor_cumulative.png", "costs_turnover.csv",
        "costs_net_returns.csv", "costs_net_returns.png", "robustness_exclusions.csv",
        "robustness_liquidity.csv", "robustness_exclusions.png", "case_study_drawdown.csv",
        "case_study_contributions.csv", "case_study_drawdown.png", "results.md",
    ]
    return {
        "actions": ["python ./src/run_extension.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [
            "src/run_extension.py",
            "src/extension_analysis.py",
            "src/table1_figure1.py",
            "src/table4_table5.py",
            "src/table4_table5_config.py",
            "src/datastream_config.py",
            "src/settings.py",
            UNIVERSE_FILE,
            PANEL_FILE,
            RETURNS_FILE,
        ] + clean_futures_files(),
        "targets": [OUTPUT_DIR / "extension" / name for name in names],
        "clean": True,
    }


def task_table2_table9():
    """Build Table 2 and Table 9 using shared futures returns."""
    from datastream_config import MANIFEST_FILE, RETURNS_FILE
    from table2_table9_config import DATA_DIR as T29_DATA
    from table2_table9_config import OUTPUT_DIR as T29_OUTPUT
    from table4_table5_config import DATA_DIR as T45_DATA
    from table4_table5_config import OUTPUT_DIR as T45_OUTPUT

    tables = ["table2", "table2_panel_c", "table9", "table9_panel_a", "table9_correlations"]
    return {
        "actions": ["python ./src/run_table2_table9.py"],
        # part4 also writes the Tables 4/5 signals/Table 5 series used in cross_checks.csv.
        "task_dep": ["futures_dataset", "table4_table5"],
        "file_dep": [
            "src/run_table2_table9.py",
            "src/table2_table9_config.py",
            "src/table2_table9_data.py",
            "src/table9_factors.py",
            "src/table2_regressions.py",
            "src/table9_spanning.py",
            "src/table2_table9_latex.py",
            "src/build_futures_signals.py",
            "src/datastream_config.py",
            "src/table4_table5.py",
            "src/table4_table5_config.py",
            "src/settings.py",
            RETURNS_FILE,
            MANIFEST_FILE,
            T45_DATA / "signals.parquet",
            T45_OUTPUT / "table5_monthly.csv",
        ],
        "targets": [T29_OUTPUT / f"{name}.{ext}" for name in tables for ext in ["csv", "tex", "html"]]
                   + [T29_OUTPUT / name for name in [
                       "table2_statistics.csv", "table2_restriction_test.csv",
                       "table9_spanning_statistics.csv", "table9_joint_tests.csv",
                       "factors_monthly.csv", "factor_memberships.csv",
                       "paper_comparison.csv", "paper_comparison_post1986.tex",
                       "cross_checks.csv", "results.md",
                       "results_macros.tex", "run_manifest.json"]]
                   + [T29_DATA / f"{name}.parquet" for name in ["characteristics", "panel_returns"]],
        "clean": [],
    }


def task_summary_stats():
    """Generate summary statistics tables"""
    file_dep = ["./src/example_table.py"]
    file_output = [
        "example_table.tex",
        "pandas_to_latex_simple_table1.tex",
    ]
    targets = [OUTPUT_DIR / file for file in file_output]

    return {
        "actions": [
            "python ./src/example_table.py",
            "python ./src/pandas_to_latex_demo.py",
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


def task_example_plot():
    """Example plots"""
    file_dep = [Path("./src") / file for file in ["example_plot.py"]]
    file_output = ["example_plot.png"]
    targets = [OUTPUT_DIR / file for file in file_output]

    return {
        "actions": [
            "python ./src/example_plot.py",
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


notebook_tasks = {
    "table4_table5_tour.ipynb.py": {
        "path": "./src/table4_table5_tour.ipynb.py",
        "file_dep": [OUTPUT_DIR / "part4/table4.csv", OUTPUT_DIR / "part4/table5.csv",
                     OUTPUT_DIR / "part4/table4_main_statistics.csv", OUTPUT_DIR / "part4/paper_comparison.csv"],
        "targets": [],
    },
    "01_example_notebook_interactive.ipynb.py": {
        "path": "./src/01_example_notebook_interactive.ipynb.py",
        "file_dep": [],
        "targets": [],
    },
}


# fmt: off
def task_run_notebooks():
    """Preps the notebooks for presentation format.
    Execute notebooks if the script version of it has been changed.
    """
    for notebook in notebook_tasks.keys():
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem  # e.g. "01_example_notebook_interactive"
        yield {
            "name": notebook,
            "actions": [
                """python -c "import sys; from datetime import datetime; print(f'Start """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
                """python -c "import sys; from datetime import datetime; print(f'End """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook_name}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
        }
# fmt: on

###############################################################
## Task below is for LaTeX compilation
###############################################################


def task_report_tables():
    """Generate the numbers and tables the LaTeX report quotes."""
    out = OUTPUT_DIR / "report"
    return {
        "actions": ["python ./src/report_tables.py"],
        "task_dep": ["futures_combine", "futures_overview", "futures_validation", "table1_figure1",
                     "replication_tolerance", "basis_diagnostic", "extension"],
        "file_dep": [
            "src/report_tables.py",
            "data_manual/paper_table1_post1986.csv",
            DATA_DIR / "futures" / "sources.csv",
            OUTPUT_DIR / "commodity_overview.csv",
            OUTPUT_DIR / "validation" / "databento_validation.csv",
            OUTPUT_DIR / "replication" / "tolerance_table.csv",
            OUTPUT_DIR / "replication" / "basis_spreading_diagnostic.csv",
            OUTPUT_DIR / "table1_figure1" / "table1_statistics.csv",
            OUTPUT_DIR / "extension" / "costs_net_returns.csv",
            OUTPUT_DIR / "extension" / "case_study_drawdown.csv",
            OUTPUT_DIR / "extension" / "case_study_contributions.csv",
            OUTPUT_DIR / "extension" / "robustness_exclusions.csv",
            OUTPUT_DIR / "extension" / "monitor_current_positions.csv",
        ],
        "targets": [out / n for n in ["report_macros.tex", "overview_table.tex",
                                      "validation_table.tex", "table1_layout.tex",
                                      "extension_costs_table.tex",
                                      "current_positions_table.tex"]],
        "clean": True,
    }


def task_compile_latex_docs():
    """Compile the final report (reports/basis_momentum_report.pdf) with XeLaTeX."""
    report = "./reports/basis_momentum_report.tex"
    generated = [
        OUTPUT_DIR / "report" / n for n in [
            "report_macros.tex", "overview_table.tex", "validation_table.tex",
            "table1_layout.tex", "extension_costs_table.tex", "current_positions_table.tex"]
    ] + [
        OUTPUT_DIR / "update" / "update_macros.tex",
        OUTPUT_DIR / "update" / "update_table.tex",
        OUTPUT_DIR / "update" / "update_cumulative.png",
        OUTPUT_DIR / "replication" / "tolerance_table.tex",
        OUTPUT_DIR / "replication" / "basis_spreading_diagnostic.tex",
        OUTPUT_DIR / "table2_table9" / "results_macros.tex",
        OUTPUT_DIR / "table4_table5" / "results_macros.tex",
        OUTPUT_DIR / "table4_table5" / "table4.tex",
        OUTPUT_DIR / "table4_table5" / "table5.tex",
        OUTPUT_DIR / "futures_data_coverage.png",
        OUTPUT_DIR / "table1_figure1" / "figure1_all_historical.png",
        OUTPUT_DIR / "validation" / "databento_validation.png",
        OUTPUT_DIR / "extension" / "monitor_cumulative.png",
        OUTPUT_DIR / "extension" / "costs_net_returns.png",
        OUTPUT_DIR / "extension" / "robustness_exclusions.png",
        OUTPUT_DIR / "extension" / "case_study_drawdown.png",
    ]
    return {
        "actions": [
            f"latexmk -xelatex -halt-on-error -interaction=nonstopmode -cd {report}",
            f"latexmk -xelatex -c -cd {report}",  # remove auxiliary files
        ],
        "task_dep": ["report_tables", "update", "table2_table9", "table4_table5"],
        "file_dep": [
            report,
            "./reports/table2_table9_section.tex",
            "./reports/table4_table5_section.tex",
            "./reports/bibliography.bib",
            "./reports/my_article_header.sty",
            "./reports/my_common_header.sty",
        ] + generated,
        "targets": ["./reports/basis_momentum_report.pdf"],
        "clean": True,
    }

sphinx_targets = [
    "./docs/index.html",
]


def task_build_chartbook_site():
    """Compile Sphinx Docs"""
    notebook_scripts = [
        Path(notebook_tasks[notebook]["path"])
        for notebook in notebook_tasks.keys()
    ]
    file_dep = [
        "./README.md",
        "./chartbook.toml",
        *notebook_scripts,
    ]

    return {
        "actions": [
            "chartbook docs build -f",
        ],  # Use docs as build destination
        "targets": sphinx_targets,
        "file_dep": file_dep,
        "task_dep": [
            "run_notebooks",
        ],
        "clean": True,
    }


def task_run_pytest():
    """Run pytest and save results to OUTPUT_DIR"""
    src_py_files = list(Path("./src").glob("*.py"))
    test_output = OUTPUT_DIR / "pytest_results.xml"

    def run_pytest():
        import subprocess

        result = subprocess.run(
            ["pytest", f"--junitxml={test_output}"],
        )
        if result.returncode != 0:
            # Remove the XML so doit won't consider the target up-to-date
            Path(test_output).unlink(missing_ok=True)
            raise RuntimeError(f"pytest failed with exit code {result.returncode}")

    return {
        "actions": [run_pytest],
        "targets": [test_output],
        "file_dep": src_py_files,
        "clean": True,
        "verbosity": 2,
    }
