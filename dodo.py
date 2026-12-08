"""The project pipeline: run ``doit`` to build everything, from the data pull to the report.

Common commands::

    doit                    # build or update everything (only what changed reruns)
    doit list               # every task, with a one-line description
    doit list --status      # which tasks are up to date (U) and which will run (R)
    doit table2             # build one exhibit (and whatever it depends on)
    doit forget table2      # make doit treat a task as out of date

How doit decides what to rerun: each task lists its input files (``file_dep``)
and output files (``targets``). doit stores a hash of every input after a
successful run (in ``.doit-db.sqlite``) and reruns a task only when an input's
content changes or a target is missing. ``code_deps`` lists the code a task runs,
including every project module it imports. Nothing in this file needs editing to
run the project: credentials and folders go in ``.env``, and the data window in
``src/settings.py``.
"""

import shutil
import sys
from os import environ
from pathlib import Path

sys.path.insert(1, "./src/")

from settings import config

DOIT_CONFIG = {
    "backend": "sqlite3",
    "dep_file": "./.doit-db.sqlite",
    "default_tasks": [
        "futures_overview",
        "futures_validation",
        "table1",
        "figure1",
        "table2",
        "table4",
        "table5",
        "table9",
        "replication_tolerance",
        "basis_diagnostic",
        "gsci_comparison",
        "update",
        "extension",
        "report_tables",
        "compile_latex_docs",
        "build_chartbook_site",
    ],
}

DATA_DIR = config("DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")

# Quiet a debugger warning when notebooks are executed.
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Paths are quoted: the project folder may contain spaces.
def jupyter_execute_notebook(notebook_path):
    """Command that runs a notebook in place."""
    return ("jupyter nbconvert --execute --to notebook "
            f'--ClearMetadataPreprocessor.enabled=True --inplace "{notebook_path}"')


def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    """Command that renders a notebook to HTML."""
    return f'jupyter nbconvert --to html --output-dir="{output_dir}" "{notebook_path}"'


def mv(from_path, to_folder):
    """Python action that moves a file into a folder (any operating system)."""

    def move():
        Path(to_folder).mkdir(parents=True, exist_ok=True)
        destination = Path(to_folder) / Path(from_path).name
        destination.unlink(missing_ok=True)  # replace an earlier copy, as `mv` does
        shutil.move(str(from_path), str(destination))

    return move


def code_deps(*scripts):
    """The scripts and every project module they import, directly or indirectly.

    Read from the source with ``ast``, so a task reruns whenever any code it
    runs changes, without a hand-maintained list of files.
    """
    import ast

    src = Path("src")
    local = {path.stem for path in src.glob("*.py")}
    seen, todo = set(), list(scripts)
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        tree = ast.parse((src / f"{module}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                todo += [a.name.split(".")[0] for a in node.names if a.name.split(".")[0] in local]
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in local:
                todo.append(node.module.split(".")[0])
    return [f"src/{module}.py" for module in sorted(seen)]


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
    from data_config import (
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
    from data_config import DATABENTO_CLEAN_DIR, clean_path, load_series_map
    from pull_databento_futures import databento_roots

    return [clean_path(t, DATABENTO_CLEAN_DIR)
            for t in databento_roots(load_series_map()).ticker.unique()]


def datastream_clean_files():
    """The clean Datastream file of each commodity."""

    from data_config import DATASTREAM_CLEAN_DIR, clean_path, load_universe

    return [clean_path(t, DATASTREAM_CLEAN_DIR) for t in load_universe().ticker]


def task_futures_databento_clean():
    """Tidy the Databento settlements into the contract-month schema."""
    from data_config import (
        DATABENTO_DEFINITIONS_FILE,
        DATABENTO_SETTLEMENTS_FILE,
        SERIES_FILE,
    )

    return {
        "actions": ["python ./src/clean_databento_futures.py"],
        "task_dep": ["futures_databento_pull"],
        "file_dep": [*code_deps("clean_databento_futures"), SERIES_FILE, DATABENTO_SETTLEMENTS_FILE, DATABENTO_DEFINITIONS_FILE],
        "targets": databento_clean_files(),
        "clean": True,
    }


def task_futures_combine():
    """Datastream through its last complete month, then Databento for CME commodities."""

    from data_config import SERIES_FILE, SOURCES_FILE, clean_path, load_universe

    return {
        "actions": ["python ./src/combine_futures_sources.py"],
        "task_dep": ["futures_clean", "futures_databento_clean"],
        "file_dep": [*code_deps("combine_futures_sources"), SERIES_FILE]
                    + datastream_clean_files() + databento_clean_files(),
        "targets": [clean_path(t) for t in load_universe().ticker] + [SOURCES_FILE],
        "clean": True,
    }


def task_futures_validation():
    """Reconcile Datastream with Databento on their overlap (the data validation)."""
    validation = OUTPUT_DIR / "validation"
    return {
        "actions": ["python ./src/validate_databento.py"],
        "task_dep": ["futures_clean", "futures_databento_clean"],
        "file_dep": [*code_deps("validate_databento")]
                    + datastream_clean_files() + databento_clean_files(),
        "targets": [validation / n for n in ["databento_validation.csv",
                                             "databento_exceptions.csv",
                                             "databento_validation.png", "results.md"]],
        "clean": True,
    }


def task_futures_clean():
    """Splice and tidy the pulled Datastream series into one file per commodity."""

    from data_config import (
        COVERAGE_FILE,
        MANIFEST_FILE,
        SERIES_FILE,
        load_series_map,
        raw_path,
    )

    series = load_series_map()
    return {
        "actions": ["python ./src/clean_datastream_futures.py"],
        "task_dep": ["futures_pull"],
        "file_dep": [*code_deps("clean_datastream_futures"), SERIES_FILE, MANIFEST_FILE]
                    + [raw_path(sid) for sid in series.loc[series.role.eq("use"), "series_id"]],
        "targets": datastream_clean_files() + [COVERAGE_FILE],
        "clean": [],
    }


def clean_futures_files():
    """The clean per-commodity files and the manifest, as file_dep for analysis tasks."""

    from data_config import MANIFEST_FILE, clean_path, load_universe

    return [clean_path(t) for t in load_universe().ticker] + [MANIFEST_FILE]


def task_futures_dataset():
    """Build shared monthly futures panel, returns and signals."""
    from data_config import PANEL_FILE, RETURNS_FILE, SERIES_FILE, SIGNALS_FILE

    return {
        "actions": ["python ./src/build_futures_dataset.py"],
        "task_dep": ["futures_combine"],
        "file_dep": [*code_deps("build_futures_dataset"), SERIES_FILE] + clean_futures_files(),
        "targets": [PANEL_FILE, RETURNS_FILE, SIGNALS_FILE],
        "clean": True,
    }


def task_futures_overview():
    """Commodity overview table and data-coverage plot."""
    from data_config import RETURNS_FILE, SIGNALS_FILE

    return {
        "actions": ["python ./src/build_commodity_overview.py",
                    "python ./src/plot_futures_coverage.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [*code_deps("build_commodity_overview", "plot_futures_coverage"), RETURNS_FILE, SIGNALS_FILE],
        "targets": [OUTPUT_DIR / "commodity_overview.csv",
                    OUTPUT_DIR / "futures_data_coverage.png"],
        "clean": True,
    }

# ---------------------------------------------------------------------------
# Exhibits: one task per table and figure, all reading the shared dataset
# ---------------------------------------------------------------------------



def dataset_files():
    """The shared signals and returns every exhibit reads."""
    from data_config import RETURNS_FILE, SIGNALS_FILE

    return [SIGNALS_FILE, RETURNS_FILE]


def task_table1():
    """Table 1: basis-momentum, basis and momentum portfolios."""
    out = OUTPUT_DIR / "table1"
    return {
        "actions": ["python ./src/run_table1.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [*code_deps("run_table1"), *dataset_files()],
        "targets": [out / name for name in [
            "monthly_portfolio_returns.csv", "table1_memberships.csv", "table1_statistics.csv",
            "table1.csv", "table1.html", "table1.tex", "high4_low4.csv"]],
        "clean": True,
    }


def task_figure1():
    """Figure 1: cumulative returns of the Table 1 High4-minus-Low4 portfolios."""
    return {
        "actions": ["python ./src/run_figure1.py"],
        "task_dep": ["table1"],
        "file_dep": [*code_deps("run_figure1"), OUTPUT_DIR / "table1" / "monthly_portfolio_returns.csv"],
        "targets": [OUTPUT_DIR / "figure1" / "figure1_all_historical.png"],
        "clean": True,
    }


def task_table2():
    """Table 2: pooled predictive regressions."""
    from data_config import MANIFEST_FILE

    out = OUTPUT_DIR / "table2"
    return {
        "actions": ["python ./src/run_table2.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [*code_deps("run_table2"), *dataset_files(),
                     MANIFEST_FILE],
        "targets": [out / f"{name}.{ext}" for name in ["table2", "table2_panel_c"]
                    for ext in ["csv", "tex", "html"]]
                   + [out / name for name in [
                       "table2_statistics.csv", "table2_restriction_test.csv",
                       "paper_comparison.csv", "results.md", "table2_macros.tex",
                       "run_manifest.json"]]
                   + [DATA_DIR / "table2" / "characteristics.parquet"],
        "clean": True,
    }


def task_table4():
    """Table 4: basis-momentum between farther-maturity contracts."""
    from data_config import MANIFEST_FILE

    out = OUTPUT_DIR / "table4"
    return {
        "actions": ["python ./src/run_table4.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [*code_deps("run_table4"), *dataset_files(), MANIFEST_FILE],
        "targets": [out / f"table4.{ext}" for ext in ["csv", "tex", "html", "png"]]
                   + [out / name for name in [
                       "table4_monthly.csv", "table4_memberships.csv", "table4_statistics.csv",
                       "table4_main_statistics.csv", "paper_comparison.csv", "run_manifest.json"]],
        "clean": True,
    }


def task_table5():
    """Table 5: basis-momentum returns decomposed into spot and roll."""
    from data_config import MANIFEST_FILE, PANEL_FILE

    out = OUTPUT_DIR / "table5"
    return {
        "actions": ["python ./src/run_table5.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [*code_deps("run_table5"), *dataset_files(), PANEL_FILE, MANIFEST_FILE]
                    + clean_futures_files(),
        "targets": [out / f"table5.{ext}" for ext in ["csv", "tex", "html", "png"]]
                   + [out / name for name in [
                       "coverage_diagnostics.csv", "roll_event_diagnostics.csv",
                       "table5_monthly.csv", "table5_memberships.csv", "table5_statistics.csv",
                       "decomposition_identity_audit.csv", "paper_comparison.csv",
                       "results.md", "table5_macros.tex", "run_manifest.json"]]
                   + [DATA_DIR / "table5" / "components.parquet"],
        "clean": True,
    }


def task_table9():
    """Table 9: basis-momentum factors against two benchmark models."""
    from data_config import MANIFEST_FILE

    out = OUTPUT_DIR / "table9"
    tables = ["table9", "table9_panel_a", "table9_correlations"]
    return {
        "actions": ["python ./src/run_table9.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [*code_deps("run_table9"), *dataset_files(), MANIFEST_FILE],
        "targets": [out / f"{name}.{ext}" for name in tables for ext in ["csv", "tex", "html"]]
                   + [out / name for name in [
                       "table9_spanning_statistics.csv", "table9_joint_tests.csv",
                       "factors_monthly.csv", "factor_memberships.csv", "paper_comparison.csv",
                       "results.md", "table9_macros.tex", "run_manifest.json"]],
        "clean": True,
    }


# ---------------------------------------------------------------------------
# Replication checks, update and extension
# ---------------------------------------------------------------------------

def task_pull_gsci_daily():
    """Download historical daily settlements or reuse the verified cache."""
    from pull_gsci_daily import (
        MANIFEST_FILE,
        RAW_DIR,
        required_series,
    )

    return {
        "actions": ["python ./src/pull_gsci_daily.py"],
        "uptodate": [False],
        "targets": [
            MANIFEST_FILE,
            *[
                RAW_DIR / f"{sid}.parquet"
                for sid in required_series()["series_id"]
            ],
        ],
        "clean": [],
    }


def task_gsci_roll():
    """Calculate monthly returns under the five-day rolling convention."""
    from data_config import PANEL_FILE, RETURNS_FILE, SERIES_FILE
    from gsci_roll import GSCI_RETURNS_FILE
    from pull_gsci_daily import (
        MANIFEST_FILE,
        RAW_DIR,
        required_series,
    )

    return {
        "actions": ["python ./src/gsci_roll.py"],
        "task_dep": ["futures_dataset", "pull_gsci_daily"],
        "file_dep": [
            *code_deps("gsci_roll"),
            PANEL_FILE,
            RETURNS_FILE,
            SERIES_FILE,
            MANIFEST_FILE,
            *[
                RAW_DIR / f"{sid}.parquet"
                for sid in required_series()["series_id"]
            ],
        ],
        "targets": [GSCI_RETURNS_FILE],
        "clean": True,
    }


def task_gsci_comparison():
    """Compare basis-momentum performance under both roll rules."""
    from data_config import PANEL_FILE
    from gsci_roll import GSCI_RETURNS_FILE
    from run_gsci_comparison import (
        COMPARISON_FILE,
        MONTHLY_FILE,
        TABLE_FILE,
    )

    return {
        "actions": ["python ./src/run_gsci_comparison.py"],
        "task_dep": ["gsci_roll"],
        "file_dep": [
            *code_deps("run_gsci_comparison"),
            PANEL_FILE,
            GSCI_RETURNS_FILE,
        ],
        "targets": [
            COMPARISON_FILE,
            MONTHLY_FILE,
            TABLE_FILE,
        ],
        "clean": True,
    }

def task_basis_diagnostic():
    """Diagnostic: which commodities drive basis's power for spreading returns."""
    from data_config import SERIES_FILE

    out = OUTPUT_DIR / "replication"
    return {
        "actions": ["python ./src/basis_spreading_diagnostic.py"],
        "task_dep": ["futures_dataset"],
        "file_dep": [*code_deps("basis_spreading_diagnostic"), SERIES_FILE,
                     *dataset_files()] + clean_futures_files(),
        "targets": [out / "basis_spreading_diagnostic.csv", out / "basis_spreading_diagnostic.tex"],
        "clean": True,
    }


def task_update():
    """The update: Table 1 sorts after the paper's sample and after publication."""
    update = OUTPUT_DIR / "update"
    return {
        "actions": ["python ./src/run_update.py"],
        "task_dep": ["table1"],
        "file_dep": [*code_deps("run_update"), OUTPUT_DIR / "table1" / "monthly_portfolio_returns.csv"],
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
        "task_dep": ["table1", "table2", "table4", "table5", "table9"],
        "file_dep": [*code_deps("replication_tolerance"),
            OUTPUT_DIR / "table1" / "table1_statistics.csv",
            *[OUTPUT_DIR / name / "paper_comparison.csv"
              for name in ["table2", "table4", "table5", "table9"]],
            OUTPUT_DIR / "table9" / "factors_monthly.csv",
            OUTPUT_DIR / "table5" / "table5_monthly.csv",],
        "targets": [replication / n for n in ["tolerance_table.csv", "tolerance_table.tex",
                                              "results.md", "cross_checks.csv"]],
        "clean": True,
    }


def task_extension():
    """Build Basis-Momentum Monitor (the extension): monitor, trading costs, robustness, case studies."""
    from data_config import PANEL_FILE, SERIES_FILE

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
        "file_dep": [*code_deps("run_extension"), SERIES_FILE,
            PANEL_FILE,
            *dataset_files(),] + clean_futures_files(),
        "targets": [OUTPUT_DIR / "extension" / name for name in names],
        "clean": True,
    }


def task_update_monitor():
    """Refresh the live soft commodities monitor from WRDS."""
    return {
        "actions": ["python src/update_monitor.py"],
        "uptodate": [False],
        "verbosity": 2,
    }

notebook_tasks = {
    "table4_table5_tour.ipynb.py": {
        "path": "./src/table4_table5_tour.ipynb.py",
        "file_dep": [OUTPUT_DIR / "table4" / "table4.csv", OUTPUT_DIR / "table5" / "table5.csv",
                     OUTPUT_DIR / "table4" / "table4_main_statistics.csv",
                     OUTPUT_DIR / "table4" / "paper_comparison.csv",
                     OUTPUT_DIR / "table5" / "paper_comparison.csv"],
        "targets": [],
    },
}


# fmt: off
def task_run_notebooks():
    """Preps the notebooks for presentation format.
    Execute notebooks if the script version of it has been changed.
    """
    for notebook in notebook_tasks:
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem  # e.g. "table4_table5_tour.ipynb"
        yield {
            "name": notebook,
            "actions": [
                """python -c "import sys; from datetime import datetime; print(f'Start """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
                f'jupytext --to notebook --output "{notebook_path}" "{pyfile_path}"',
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
                OUTPUT_DIR / notebook_path.name,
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
        "task_dep": ["futures_combine", "futures_overview", "futures_validation", "table1",
                     "table2", "table9", "replication_tolerance", "basis_diagnostic", "extension"],
        "file_dep": [*code_deps("report_tables"),
            OUTPUT_DIR / "table2" / "paper_comparison.csv",
            OUTPUT_DIR / "table9" / "paper_comparison.csv",
            DATA_DIR / "futures" / "sources.csv",
            OUTPUT_DIR / "commodity_overview.csv",
            OUTPUT_DIR / "validation" / "databento_validation.csv",
            OUTPUT_DIR / "replication" / "tolerance_table.csv",
            OUTPUT_DIR / "replication" / "basis_spreading_diagnostic.csv",
            OUTPUT_DIR / "table1" / "table1_statistics.csv",
            OUTPUT_DIR / "extension" / "costs_net_returns.csv",
            OUTPUT_DIR / "extension" / "case_study_drawdown.csv",
            OUTPUT_DIR / "extension" / "case_study_contributions.csv",
            OUTPUT_DIR / "extension" / "robustness_exclusions.csv",
            OUTPUT_DIR / "extension" / "monitor_current_positions.csv",],
        "targets": [out / n for n in ["report_macros.tex", "overview_table.tex",
                                      "validation_table.tex", "table1_layout.tex",
                                      "paper_comparison_post1986.tex",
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
            "table1_layout.tex", "paper_comparison_post1986.tex",
            "extension_costs_table.tex", "current_positions_table.tex"]
    ] + [
        OUTPUT_DIR / "update" / "update_macros.tex",
        OUTPUT_DIR / "update" / "update_table.tex",
        OUTPUT_DIR / "update" / "update_cumulative.png",
        OUTPUT_DIR / "replication" / "tolerance_table.tex",
        OUTPUT_DIR / "replication" / "basis_spreading_diagnostic.tex",
        OUTPUT_DIR / "gsci" / "roll_comparison.tex",
        *[OUTPUT_DIR / "table2" / f"{name}.tex" for name in ["table2_macros", "table2",
                                                               "table2_panel_c"]],
        *[OUTPUT_DIR / "table9" / f"{name}.tex" for name in ["table9_macros", "table9",
                                                               "table9_panel_a",
                                                               "table9_correlations"]],
        OUTPUT_DIR / "table4" / "table4.tex",
        OUTPUT_DIR / "table5" / "table5.tex",
        OUTPUT_DIR / "table5" / "table5_macros.tex",
        OUTPUT_DIR / "futures_data_coverage.png",
        OUTPUT_DIR / "figure1" / "figure1_all_historical.png",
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
        "task_dep": ["report_tables", "update", "figure1", "table2", "table4", "table5", "table9", "gsci_comparison",],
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

def task_chartbook_charts():
    """Generate all interactive and static ChartBook exhibits."""

    chart_names = [
        "historical_figure1",
        "data_coverage",
        "data_validation",
        "monitor_performance",
        "trading_costs",
        "robustness",
        "drawdown_attribution",
    ]

    extension_inputs = [
        "monitor_long_short.csv",
        "monitor_rolling.csv",
        "costs_net_returns.csv",
        "robustness_exclusions.csv",
        "case_study_contributions.csv",
        "case_study_drawdown.csv",
    ]
    from data_config import SIGNALS_FILE

    return {
        "actions": [
            "python ./src/build_chartbook_charts.py",
        ],
        "task_dep": [
            "futures_overview",
            "futures_validation",
            "table1",
            "figure1",
            "update",
            "extension",
        ],
        "file_dep": [
            *code_deps(
                "build_chartbook_charts",
                "run_update",
                "analysis_config",               
            ),
            OUTPUT_DIR / "table1"
            / "monthly_portfolio_returns.csv",
            OUTPUT_DIR / "figure1"
            / "figure1_all_historical.png",
            OUTPUT_DIR / "futures_data_coverage.png",
            OUTPUT_DIR / "validation"
            / "databento_validation.png",
            *[
                OUTPUT_DIR / "extension" / name
                for name in extension_inputs
            ],
            SIGNALS_FILE,
            *datastream_clean_files(),
            *databento_clean_files(),
        ],
        "targets": [
            OUTPUT_DIR / "update"
            / "update_interactive.html",
            *[
                OUTPUT_DIR / "chartbook" / f"{name}.html"
                for name in chart_names
            ],
            OUTPUT_DIR / "chartbook"
            / "futures_coverage_data.csv",
            OUTPUT_DIR / "chartbook"
            / "databento_matched_returns.csv",
        ],
        "clean": True,
    }
    
def task_build_chartbook_site():
    """Build the ChartBook website from pipeline outputs."""

    import tomllib

    with open("chartbook.toml", "rb") as f:
        manifest = tomllib.load(f)

    registered_files = [
        Path(entry["path"])
        for section in ["charts", "dataframes", "notebooks"]
        for entry in manifest.get(section, {}).values()
        if "path" in entry
    ]

    methodology_files = list(
        Path("docs_src").rglob("*.md")
    )

    branding_files = [
        Path(manifest["project"][key])
        for key in ("logo", "favicon")
        if manifest.get("project", {}).get(key)
    ]

    return {
        "actions": [
            "chartbook docs build -f",
        ],
        "targets": [
            Path("docs/index.html"),
            Path("docs/cb/charts.html"),
        ],
        "file_dep": [
            Path("README.md"),
            Path("chartbook.toml"),
            *methodology_files,
            *registered_files,
            *branding_files,
        ],
        "task_dep": [
            "run_notebooks",
            "chartbook_charts",
            "table1",
            "table2",
            "table4",
            "table5",
            "table9",
            "extension",
            "update",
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
            ["pytest", f"--junitxml={test_output}"], check=False,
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
