"""Committed, non-secret settings for the Table 2 and Table 9 replication.

Sample dates and the clean Datastream futures are shared with Tables 4/5 (single
source of truth in ``table4_table5_config`` and ``datastream_config``) so all exhibits
are evaluated on the same months. ``TABLE45_DATA_DIR`` is the Table 4/5 data folder,
which holds the Tables 4/5 signals used in the cross-checks.
"""

from pathlib import Path

from analysis_config import BASE_DIR, N_EXTREME, SAMPLE_END, SAMPLE_START, UNIVERSE_FILE
from datastream_config import CLEAN_DIR, MANIFEST_FILE
from settings import config
from table4_table5_config import DATA_DIR as TABLE45_DATA_DIR

DATA_DIR = Path(config("DATA_DIR")) / "table2_table9"
OUTPUT_DIR = Path(config("OUTPUT_DIR")) / "table2_table9"

# Paper: pooled-regression standard errors are clustered by month (Table 2);
# spanning regressions use Newey-West with one lag (Table 9 / JF Table III).
NW_LAGS = 1

# Returns enter the pooled regressions in percent per month and characteristics
# as decimals, which reproduces the paper's coefficient scale (lambda_BM ~ 10).
RETURN_SCALE = 100.0

__all__ = [
    "BASE_DIR",
    "CLEAN_DIR",
    "DATA_DIR",
    "MANIFEST_FILE",
    "NW_LAGS",
    "N_EXTREME",
    "OUTPUT_DIR",
    "RETURN_SCALE",
    "SAMPLE_END",
    "SAMPLE_START",
    "TABLE45_DATA_DIR",
    "UNIVERSE_FILE",
]
