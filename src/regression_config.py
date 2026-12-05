"""Committed, non-secret settings for Manan's Table 2 and Table 9 replication.

Sample dates and the clean Datastream futures are shared with Part 4 (single
source of truth in ``part4_config`` and ``datastream_config``) so all exhibits
are evaluated on the same months. ``RAW_CACHE_DIR`` is Part 4's data folder,
which holds the Part 4 signals used in the cross-checks.
"""

from pathlib import Path

from datastream_config import CLEAN_DIR, MANIFEST_FILE
from part4_config import BASE_DIR, N_EXTREME, SAMPLE_END, SAMPLE_START, UNIVERSE_FILE
from part4_config import DATA_DIR as RAW_CACHE_DIR
from settings import config

DATA_DIR = Path(config("DATA_DIR")) / "regressions"
OUTPUT_DIR = Path(config("OUTPUT_DIR")) / "regressions"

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
    "RAW_CACHE_DIR",
    "RETURN_SCALE",
    "SAMPLE_END",
    "SAMPLE_START",
    "UNIVERSE_FILE",
]
