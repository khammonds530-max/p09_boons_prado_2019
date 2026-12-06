"""Every analysis setting and output location, in one place.

Data locations and the series map are in ``data_config.py``; the data window
(``START_DATE``, ``PAPER_END_DATE``, ``END_DATE``) is committed in
``settings.py``. Everything that decides how the exhibits are computed, and
where each one writes its outputs, is here, so a reader can see in one file
what produces the reported numbers. Locations follow ``DATA_DIR`` and
``OUTPUT_DIR`` from ``settings.config`` (and so ``.env``).
"""

from pathlib import Path

import pandas as pd

from settings import PAPER_END_DATE, config

BASE_DIR = Path(config("BASE_DIR"))
DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

# ---------------------------------------------------------------------------
# Samples (holding months)
# ---------------------------------------------------------------------------

# The replication sample: the paper's post-1986 subsample (the Szymanowska et
# al. (2014) period) through the end of the paper's sample. Tables 2, 4, 5, 9.
SAMPLE_START = "1986-01"
SAMPLE_END = PAPER_END_DATE.strftime("%Y-%m")
# The paper's own post-1986 column starts one month later (Table 1 and the
# comparisons with it).
PAPER_WINDOW = ("1986-02", SAMPLE_END)
# After the paper's sample, and around publication (Journal of Finance 74(1),
# February 2019): the update and the extension.
POST_SAMPLE_START = str(pd.Period(SAMPLE_END, freq="M") + 1)
PUBLISHED = "2019-02"
POST_PUBLICATION_START = str(pd.Period(PUBLISHED, freq="M") + 1)

# ---------------------------------------------------------------------------
# Portfolios and inference
# ---------------------------------------------------------------------------

# High4 and Low4 hold the four highest- and lowest-ranked commodities.
N_EXTREME = 4
# Two-sided 5% significance, used when comparing with the paper and in the update.
T_SIGNIFICANT = 1.96
# Tables 2 and 9: returns in percent per month and characteristics as decimals
# reproduce the paper's coefficient scale; spanning regressions use Newey-West
# with one lag (pooled regressions cluster by month).
RETURN_SCALE = 100.0
NW_LAGS = 1
# Tables 4 and 5: the supplied tables' t statistics match monthly iid standard
# errors (HAC(1) sensitivity statistics are exported too); portfolio agreement
# counts the same commodity on the same side of both sorts; tolerance for the
# multiplicative decomposition identity.
TSTAT_METHOD = "iid"
OVERLAP_MODE = "same_side"
IDENTITY_ATOL = 1e-12

# ---------------------------------------------------------------------------
# Output and intermediate folders, one per exhibit or rubric item
# ---------------------------------------------------------------------------

TABLE1_DIR = OUTPUT_DIR / "table1"
FIGURE1_DIR = OUTPUT_DIR / "figure1"
TABLE2_DIR = OUTPUT_DIR / "table2"
TABLE4_DIR = OUTPUT_DIR / "table4"
TABLE5_DIR = OUTPUT_DIR / "table5"
TABLE9_DIR = OUTPUT_DIR / "table9"
VALIDATION_DIR = OUTPUT_DIR / "validation"
REPLICATION_DIR = OUTPUT_DIR / "replication"
UPDATE_DIR = OUTPUT_DIR / "update"
EXTENSION_DIR = OUTPUT_DIR / "extension"
REPORT_DIR = OUTPUT_DIR / "report"

# Intermediate data an exhibit builds on top of the shared futures dataset:
# Table 2's characteristic panel and Table 5's spot/roll components.
TABLE2_DATA_DIR = DATA_DIR / "table2"
TABLE5_DATA_DIR = DATA_DIR / "table5"
