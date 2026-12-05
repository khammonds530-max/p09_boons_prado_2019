"""Committed, non-secret settings for Doris's historical Part 4 replication.

Locations follow ``DATA_DIR``/``OUTPUT_DIR`` from ``settings.config`` (and so
``.env``). The data window is not set here: the pull window is ``START_DATE``
to ``END_DATE`` in ``settings.py``, and the replication sample ends at the
paper's ``PAPER_END_DATE``.
"""

from pathlib import Path

from datastream_config import CLEAN_DIR, UNIVERSE_FILE  # noqa: F401 (re-exported)
from settings import PAPER_END_DATE, config

BASE_DIR = Path(config("BASE_DIR"))
DATA_DIR = Path(config("DATA_DIR")) / "part4"
OUTPUT_DIR = Path(config("OUTPUT_DIR")) / "part4"
# Holding months evaluated: the Szymanowska et al. (2014) subsample used by the
# paper (from January 1986) through the end of the paper's sample.
SAMPLE_START = "1986-01"
SAMPLE_END = PAPER_END_DATE.strftime("%Y-%m")
N_EXTREME = 4
# The supplied table's mean t statistics are consistent with monthly iid SEs.
# Also export HAC(1) sensitivity statistics; do not silently replace the main SE.
TSTAT_METHOD = "iid"
# Signed portfolio agreement: same commodity on the same side of both sorts.
# Export union overlap too, because the caption alone does not resolve this convention.
OVERLAP_MODE = "same_side"
IDENTITY_ATOL = 1e-12
