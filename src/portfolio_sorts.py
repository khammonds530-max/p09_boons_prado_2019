"""Portfolio sorts and summary statistics shared by every exhibit.

Table 1, the Table 2/9 factors, Tables 4 and 5, the update and the extension
all form High4/Mid/Low4 portfolios and summarize monthly returns the same way:

- ``sort_members``: the four highest- and lowest-ranked commodities on a signal
  at formation (ties broken by name), the rest in Mid;
- ``portfolio_mean``: an equal-weighted portfolio return that is missing if any
  preselected member's return is missing (no reweighting after outcomes);
- ``summary_stats`` / ``summarize``: annualized mean, iid t statistic, Sharpe
  ratio and a HAC(1) sensitivity t statistic.
"""

import numpy as np
import pandas as pd

from analysis_config import N_EXTREME


def sort_members(frame, signal, n=N_EXTREME):
    """Select fixed extremes using signal only; commodity names break ties."""
    eligible = frame.loc[np.isfinite(frame[signal])].sort_values([signal, "commodity"])
    if len(eligible) < 2 * n:
        return None
    return {
        "Low4": eligible.head(n).commodity.tolist(),
        "Mid": eligible.iloc[n:-n].commodity.tolist(),
        "High4": eligible.tail(n).commodity.tolist(),
    }


def portfolio_mean(values, members):
    """Return missing if ANY preselected member has a missing outcome."""
    if not members:
        return np.nan
    selected = values.reindex(members)
    return selected.mean() if np.isfinite(selected).all() else np.nan


def summary_stats(series):
    """Annual arithmetic mean (%), iid t, annual Sharpe and HAC(1) sensitivity."""
    x = np.asarray(series.dropna(), dtype=float)
    n = len(x)
    if n < 2:
        return {
            "n_months": n,
            "avg_ret": np.nan,
            "t_stat": np.nan,
            "sharpe": np.nan,
            "t_hac1": np.nan,
        }
    mean, std = x.mean(), x.std(ddof=1)
    iid_se = std / np.sqrt(n)
    return {
        "n_months": n,
        "avg_ret": 1200 * mean,
        "t_stat": mean / iid_se if iid_se else np.nan,
        "sharpe": np.sqrt(12) * mean / std if std else np.nan,
    }


def summarize(frame, keys):
    """Preserve calendar spacing for HAC(1), including conditional sample gaps."""
    rows = []
    for key, group in frame.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        stats = summary_stats(group.value)
        valid = group.dropna(subset=["value"]).copy()
        x = valid.value.to_numpy()
        if len(x) >= 2:
            errors = x - x.mean()
            month = pd.PeriodIndex(valid.month, freq="M").asi8
            order = np.argsort(month)
            month, errors = month[order], errors[order]
            lag_products = (errors[1:] * errors[:-1])[np.diff(month) == 1].sum()
            variance = (
                (np.dot(errors, errors) + lag_products)
                / len(x) ** 2
                * len(x)
                / (len(x) - 1)
            )
            stats["t_hac1"] = x.mean() / np.sqrt(variance) if variance > 0 else np.nan
        else:
            stats["t_hac1"] = np.nan
        stats.update(
            first_holding_month=valid.holding_month.min() if len(valid) else None,
            last_holding_month=valid.holding_month.max() if len(valid) else None,
        )
        rows.append(dict(zip(keys, key), **stats))
    return pd.DataFrame(rows)
