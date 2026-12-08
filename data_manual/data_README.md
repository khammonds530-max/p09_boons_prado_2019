# Committed input

`datastream_series.csv` is the one hand-made input the pipeline cannot pull: the
32 WRDS Datastream series behind the project's 21 commodities. Each row says which
series a commodity uses (`role = use`) or is only checked against (`check`), the
delivery months a series covers (how the rough rice, gasoline and lumber splices
work), and a note.

It also defines the commodity universe: every commodity with a `use` series is in
the sample (`data_config.load_universe`). Everything else is downloaded into the
git-ignored `_data/` folder. The paper's own numbers, used only for comparison,
are in the code next to each table (`paper_targets` in `src/run_table*.py`).
