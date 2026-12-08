"""Helpers every exhibit's run script shares.

- ``within_sample``: keep the paper's holding months (signals formed before
  the sample may still be used);
- ``render`` and ``render_with_preview``: write a display table as CSV, LaTeX
  and HTML (and a PNG preview);
- ``code_hashes``: provenance hashes for ``run_manifest.json``;
- ``num``, ``pval``, ``pclause``, ``stars``, ``tabular``, ``row``,
  ``macro_file``: LaTeX formatting for the report. Negative numbers and
  inequalities use ``\\ensuremath`` so each macro works in text and math mode.
"""

import hashlib

import numpy as np
import pandas as pd

from analysis_config import BASE_DIR, SAMPLE_END, SAMPLE_START

# ---------------------------------------------------------------------------
# Sample and provenance
# ---------------------------------------------------------------------------


def within_sample(frame):
    """Filter on realized holding month, retaining pre-1986 signal warmup."""
    month = pd.PeriodIndex(frame.holding_month, freq="M")
    keep = (month >= pd.Period(SAMPLE_START)) & (month <= pd.Period(SAMPLE_END))
    return frame.loc[keep].copy()


def code_hashes(names):
    """SHA-256 of each named project file (paths relative to the project root)."""
    return {name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest() for name in names}


def file_hash(path):
    """SHA-256 of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Display tables
# ---------------------------------------------------------------------------

HTML_STYLE = ('<meta charset="utf-8"><style>body{font:16px Georgia;margin:40px}'
              "table{border-collapse:collapse}td,th{padding:8px 12px;border-bottom:1px solid #ddd}"
              "th{background:#eef2f5}</style>")


def render(frame, path, title, subtitle, latex):
    """Write CSV and an HTML preview of a display table, plus its report LaTeX."""
    frame.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".tex").write_text(latex)
    path.with_suffix(".html").write_text(
        HTML_STYLE + f"<h2>{title}</h2><p>{subtitle}</p>" + frame.to_html(index=False, border=0)
    )


def render_with_preview(frame, path, number, subtitle):
    """CSV, plain LaTeX, HTML and a PNG preview of a display table (Tables 4 and 5)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".tex").write_text(frame.to_latex(index=False, escape=True))
    path.with_suffix(".html").write_text(
        '<meta charset="utf-8"><style>body{font:16px Georgia;margin:40px}table{border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ddd}th{background:#eef2f5}</style>'
        + f"<h2>Table {number}: WRDS replication</h2><p>{subtitle}</p>"
        + frame.to_html(index=False, border=0)
    )
    fig, ax = plt.subplots(figsize=(16, 8 if number == 4 else 5))
    ax.axis("off")
    table = ax.table(
        cellText=frame.values,
        colLabels=frame.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10 if number == 4 else 9)
    table.scale(1, 1.65)
    table.auto_set_column_width(list(range(len(frame.columns))))
    for (r, _c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#e8eff6")
            cell.set_text_props(weight="bold")
    ax.set_title(
        f"Table {number}: WRDS historical replication\n{subtitle}",
        fontsize=13,
        pad=20,
    )
    fig.savefig(path.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX formatting
# ---------------------------------------------------------------------------


def num(value, digits=2):
    """Fixed-decimal number with a typographic minus sign; blank for missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = f"{value:.{digits}f}"
    return r"\ensuremath{-}" + text[1:] if text.startswith("-") else text


def pval(p):
    """Bare p-value for a table cell, floored at 0.001."""
    return r"\ensuremath{<}0.001" if p < 0.001 else f"{p:.3f}"


def pclause(p):
    """Complete clause for prose, e.g. p < 0.001 or p = 0.003, valid in any mode."""
    return r"\ensuremath{p<0.001}" if p < 0.001 else rf"\ensuremath{{p={p:.3f}}}"


def stars(t):
    """Two-sided normal significance stars for |t| (10/5/1%)."""
    level = sum(abs(t) >= c for c in (1.645, 1.96, 2.576))
    return f"$^{{{'*' * level}}}$" if level else ""


def tabular(spec, header, body):
    """Assemble a booktabs tabular from pre-formatted LaTeX rows."""
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\",
                      r"\midrule", *body, r"\bottomrule", r"\end{tabular}", ""])


def row(*cells):
    """One tabular row."""
    return " & ".join(cells) + r" \\"


def macro_file(macros):
    """``\\newcommand`` definitions, so a clash with another section's macro fails loudly."""
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n"


def paper_value(comparison, sample, key, statistic, column="paper_value"):
    """One value from a ``paper_comparison`` frame (paper target or our estimate)."""
    hit = comparison.loc[comparison.paper_sample.eq(sample) & comparison.key.eq(key)
                         & comparison.statistic.eq(statistic)]
    return hit.iloc[0][column]
