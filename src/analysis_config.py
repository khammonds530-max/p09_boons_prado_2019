"""Committed analysis settings shared by every replicated exhibit.

All exhibits are evaluated on the same holding months and the same portfolio
size, so these live in one place. Locations come from ``settings.config``; the
data window itself (``START_DATE``, ``END_DATE``) is in ``settings.py``, and the
replication sample ends at the paper's ``PAPER_END_DATE``.
"""

from pathlib import Path

from datastream_config import CLEAN_DIR, UNIVERSE_FILE  # noqa: F401 (re-exported)
from settings import PAPER_END_DATE, config

BASE_DIR = Path(config("BASE_DIR"))
# Holding months evaluated: the Szymanowska et al. (2014) subsample used by the
# paper (from January 1986) through the end of the paper's sample.
SAMPLE_START = "1986-01"
SAMPLE_END = PAPER_END_DATE.strftime("%Y-%m")
# High4 and Low4 portfolios hold the four highest- and lowest-ranked commodities.
N_EXTREME = 4
