"""Committed, non-secret settings for Manan's Table 2 and Table 9 replication.

Sample dates and the raw WRDS cache are shared with Part 4 (single source of
truth in ``part4_config``) so all exhibits are evaluated on the same months.
"""

from part4_config import BASE_DIR, N_EXTREME, SAMPLE_END, SAMPLE_START, UNIVERSE_FILE
from part4_config import DATA_DIR as RAW_CACHE_DIR

DATA_DIR = BASE_DIR / "_data" / "regressions"
OUTPUT_DIR = BASE_DIR / "_output" / "regressions"

# Paper: pooled-regression standard errors are clustered by month (Table 2);
# spanning regressions use Newey-West with one lag (Table 9 / JF Table III).
NW_LAGS = 1

# Returns enter the pooled regressions in percent per month and characteristics
# as decimals, which reproduces the paper's coefficient scale (lambda_BM ~ 10).
RETURN_SCALE = 100.0

__all__ = [
    "BASE_DIR",
    "DATA_DIR",
    "NW_LAGS",
    "N_EXTREME",
    "OUTPUT_DIR",
    "RAW_CACHE_DIR",
    "RETURN_SCALE",
    "SAMPLE_END",
    "SAMPLE_START",
    "UNIVERSE_FILE",
]
