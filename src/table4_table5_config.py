"""Committed settings for Tables 4 and 5 (maturity effects, spot/roll decomposition).

Shared sample settings come from ``analysis_config``. Locations follow
``DATA_DIR``/``OUTPUT_DIR`` from ``settings.config`` (and so ``.env``).
"""

from pathlib import Path

from analysis_config import (  # noqa: F401 (re-exported)
    BASE_DIR,
    CLEAN_DIR,
    N_EXTREME,
    SAMPLE_END,
    SAMPLE_START,
    UNIVERSE_FILE,
)
from settings import config

DATA_DIR = Path(config("DATA_DIR")) / "table4_table5"
OUTPUT_DIR = Path(config("OUTPUT_DIR")) / "table4_table5"
# The supplied table's mean t statistics are consistent with monthly iid SEs.
# Also export HAC(1) sensitivity statistics; do not silently replace the main SE.
TSTAT_METHOD = "iid"
# Signed portfolio agreement: same commodity on the same side of both sorts.
# Export union overlap too, because the caption alone does not resolve this convention.
OVERLAP_MODE = "same_side"
IDENTITY_ATOL = 1e-12
