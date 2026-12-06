"""Project settings: the data window, and where data and outputs go.

What a user sets
----------------
- **Credentials and folders** go in ``.env`` (copy ``.env.example``):
  ``WRDS_USERNAME``, ``DATABENTO_API_KEY`` and, optionally, ``DATA_DIR`` and
  ``OUTPUT_DIR``. Nothing in the code needs editing for a new machine.
- **The data window** is the three dates below. They are committed constants,
  never read from ``.env``, so everyone who builds a commit gets the same
  numbers. To bring the data up to date, run ``python src/refresh_monitor.py``:
  it moves ``END_DATE`` to the newest complete month and reruns ``doit``.

Everything else (samples, portfolio and inference choices, output folders) is
in ``analysis_config.py``; data paths are in ``data_config.py``.

Other modules read settings with ``config``, which looks in order at: the
command line (``--DATA_DIR=...``), environment variables and ``.env``, then the
defaults below. Running this file creates the data and output folders.
"""

import sys
from datetime import datetime
from pathlib import Path

from decouple import config as _config

# ---------------------------------------------------------------------------
# The data window (committed constants: edit here, or run refresh_monitor.py)
# ---------------------------------------------------------------------------

## START_DATE is the start of Boons and Prado's sample (July 1959, the inception
## of futures trading in their CRB data). WRDS Datastream begins in 1973, so the
## pull asks for the paper's window and takes whatever Datastream has.
START_DATE = datetime.strptime("1959-07-01", "%Y-%m-%d")
## PAPER_END_DATE is the end of the paper's sample (February 2014): the
## replication exhibits stop here, so their numbers are comparable to the paper.
PAPER_END_DATE = datetime.strptime("2014-02-28", "%Y-%m-%d")
## END_DATE is the data cutoff of this edition, used by the update and the
## monitor: the last month-end with prices for all 21 commodities, from WRDS
## Datastream and, for the CME contracts after Datastream ends, Databento.
## `python src/refresh_monitor.py` moves it to the newest such month; commit it.
END_DATE = datetime.strptime("2026-11-30", "%Y-%m-%d")

COMMITTED_CONSTANTS = ("START_DATE", "PAPER_END_DATE", "END_DATE")

# ---------------------------------------------------------------------------
# Defaults for the settings a user may override in .env
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).absolute().parent.parent


def find_all_caps_cli_vars(argv=sys.argv):
    """Settings given on the command line as ``--NAME=value`` or ``--NAME value``.

    >>> find_all_caps_cli_vars(["x.py", "--DATA_DIR=/data", "--OUTPUT_DIR", "/out", "--f=k"])
    {'DATA_DIR': '/data', 'OUTPUT_DIR': '/out'}
    """
    result = {}
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--") and "=" in arg and arg[2:].split("=")[0].isupper():
            name, value = arg[2:].split("=", 1)
            result[name] = value
        elif (arg.startswith("--") and arg[2:].isupper() and i + 1 < len(argv)
              and not argv[i + 1].startswith("--")):
            result[arg[2:]] = argv[i + 1]
            i += 1  # the next argument was this option's value
        i += 1
    return result


cli_vars = find_all_caps_cli_vars()
if "BASE_DIR" in cli_vars:
    BASE_DIR = Path(cli_vars["BASE_DIR"])


def if_relative_make_abs(path):
    """An absolute path; relative paths are taken from the project root."""
    path = Path(path)
    return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()


defaults = {
    "BASE_DIR": BASE_DIR,
    "DATA_DIR": if_relative_make_abs("_data"),
    "MANUAL_DATA_DIR": if_relative_make_abs("data_manual"),
    "OUTPUT_DIR": if_relative_make_abs("_output"),
    # Credentials default to empty, so every module imports and the offline
    # tests run on a machine with no .env (for example the CI runner).
    "WRDS_USERNAME": "",
    "DATABENTO_API_KEY": "",
}


def config(var_name, default=None, cast=None, settings_py_defaults=defaults,
           cli_vars=cli_vars, convert_dir_vars_to_abs_path=True):
    """One setting, from the command line, the environment or ``.env``, or the defaults.

    Settings whose name contains ``DIR`` are returned as absolute paths. The
    committed dates are refused: import them from this module instead.
    """
    if var_name in COMMITTED_CONSTANTS:
        raise ValueError(
            f"{var_name} is a committed constant in settings.py, not a setting: "
            f"`from settings import {var_name}`. It is never read from .env, "
            "the environment, or the command line."
        )

    def finish(value):
        if cast is not None:
            value = cast(value)
        if "DIR" in var_name and convert_dir_vars_to_abs_path:
            value = if_relative_make_abs(value)
        return value

    # 1. Command line
    if cli_vars.get(var_name) is not None:
        return finish(cli_vars[var_name])
    # 2. Environment variables and .env
    missing = object()
    env_value = _config(var_name, default=missing)
    if env_value is not missing:
        return finish(env_value)
    # 3. The defaults above
    if var_name in settings_py_defaults:
        value = settings_py_defaults[var_name]
        return cast(value) if cast is not None else value
    # 4. The caller's default, or a clear error
    if default is not None:
        return cast(default) if cast is not None else default
    raise ValueError(
        f"Setting '{var_name}' is not defined. Set it in .env ({var_name}=value), "
        f"as an environment variable, or on the command line (--{var_name}=value)."
    )


def create_directories():
    """Create the data and output folders."""
    config("DATA_DIR").mkdir(parents=True, exist_ok=True)
    config("OUTPUT_DIR").mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    create_directories()
