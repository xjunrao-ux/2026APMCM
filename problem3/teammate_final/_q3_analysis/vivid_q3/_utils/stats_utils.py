#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export statistical tables in LaTeX (booktabs) or Markdown.

Examples:
    from _utils.stats_utils import regression_table, descriptive_table

    # LaTeX table for PDF output.
    regression_table([model1, model2], ['OLS', 'Logistic'], 'figures/TABLE_reg.tex')

    # Markdown table for document authoring.
    regression_table([model1, model2], ['OLS', 'Logistic'], 'figures/TABLE_reg.md')

    # Export both formats.
    regression_table(..., output='figures/TABLE_reg.tex', also_markdown=True)

Use a Markdown table when incorporating it into a Word document.
"""
import os
import numpy as np


def _stars(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ''
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.1: return '*'
    return ''


def _fmt(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ''
    if abs(x) >= 1000: return f'{x:,.0f}'
    return f'{x:.{d}f}'


def _write(lines, output):
    os.makedirs(os.path.dirname(output) if os.path.dirname(output) else '.', exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'Saved: {output}')


# ---------------------------------------------------------------------------
# Markdown formatting.
# ---------------------------------------------------------------------------

def _md_table(headers: list[str], rows: list[list[str]],
              caption: str = '', label: str = '',
              note: str = '') -> list[str]:
    """Render a Markdown table with an optional caption, note, and label.

    Example:
        **Table X. Title**
        
        | h1 | h2 | h3 |
        |---|---|---|
        | c1 | c2 | c3 |
        
        > Note. Example note.
    """
    L = []
    if caption:
        L.append(f'**{caption}**')
        L.append('')
    # Column labels.
    L.append('| ' + ' | '.join(str(h) for h in headers) + ' |')
    # Header separator.
    L.append('|' + '|'.join(['---'] * len(headers)) + '|')
    # Table body.
    for row in rows:
        # Escape pipe characters inside cells.
        cells = [str(c).replace('|', r'\|') for c in row]
        L.append('| ' + ' | '.join(cells) + ' |')
    if note:
        L.append('')
        # Remove LaTeX escapes from the note.
        note_md = note.replace('\\%', '%').replace('\\_', '_').replace('\\\\', '')
        L.append(f'> Note. {note_md}')
    if label:
        # Preserve cross-reference labels as HTML comments.
        L.append('')
        L.append(f'<!-- label: {label} -->')
    return L


def _is_markdown_output(output: str) -> bool:
    """Check whether the destination has a Markdown extension."""
    return output.lower().endswith('.md') or output.lower().endswith('.markdown')


def _markdown_companion(output: str) -> str:
    """Return the matching Markdown destination for a LaTeX table."""
    base, _ = os.path.splitext(output)
    return base + '.md'


# ---------------------------------------------------------------------------
# Regression tables.
# ---------------------------------------------------------------------------

def regression_table(models, col_labels=None, output='figures/TABLE_regression.tex',
                     caption='Regression results', label='tab:regression',
                     note='Standard errors in parentheses. *, **, and *** indicate significance at 10\\%, 5\\%, and 1\\%, respectively.',
                     also_markdown: bool = False):
    """Render statsmodels results as LaTeX or Markdown based on the output suffix.

    Args:
        models: Statsmodels results or dictionaries.
        col_labels: Column labels.
        output: Destination ending in .tex or .md.
        caption: Table title.
        label: Cross-reference label for LaTeX or a Markdown HTML comment.
        note: Table note.
        also_markdown: Also export Markdown when the destination is LaTeX.
    """
    results = []
    for m in models:
        if isinstance(m, dict):
            results.append(m)
        else:
            results.append({
                'params': dict(m.params), 'bse': dict(m.bse), 'pvalues': dict(m.pvalues),
                'rsquared': getattr(m, 'rsquared', None),
                'rsquared_adj': getattr(m, 'rsquared_adj', None),
                'nobs': int(m.nobs),
            })
    if col_labels is None:
        col_labels = [f'({i+1})' for i in range(len(results))]
    all_vars = []
    seen = set()
    for r in results:
        for v in r['params']:
            if v not in seen and v not in ('const', 'Intercept'):
                all_vars.append(v); seen.add(v)
    for r in results:
        for v in ('const', 'Intercept'):
            if v in r['params'] and v not in seen:
                all_vars.append(v); seen.add(v)

    is_md = _is_markdown_output(output)

    if is_md:
        # Markdown export.
        headers = [''] + col_labels
        rows = []
        for var in all_vars:
            # Coefficient row.
            cells = [str(var)]
            for r in results:
                if var in r['params']:
                    cells.append(f'{_fmt(r["params"][var])}{_stars(r["pvalues"].get(var))}')
                else:
                    cells.append('')
            rows.append(cells)
            # Standard errors in parentheses, with a blank row label.
            se_cells = ['']
            for r in results:
                if var in r.get('bse', {}):
                    se_cells.append(f'({_fmt(r["bse"][var])})')
                else:
                    se_cells.append('')
            rows.append(se_cells)
        # Number of observations.
        rows.append(['$N$'] + [f'{int(r.get("nobs",0)):,}' for r in results])
        # Coefficient of determination.
        r2 = [_fmt(r.get('rsquared'), 3) for r in results]
        if any(r2):
            rows.append(['$R^2$'] + r2)
        L = _md_table(headers, rows, caption=caption, label=label, note=note)
        _write(L, output)
        return

    # LaTeX export.
    n_cols = len(results)
    L = []
    L.append('\\begin{table}[htbp]')
    L.append('\\centering')
    L.append(f'\\caption{{{caption}}}')
    L.append(f'\\label{{{label}}}')
    L.append('\\begin{tabular}{l' + 'c' * n_cols + '}')
    L.append('\\toprule')
    L.append(' & '.join([''] + col_labels) + ' \\\\')
    L.append('\\midrule')
    for var in all_vars:
        cells = []
        for r in results:
            if var in r['params']:
                cells.append(f'{_fmt(r["params"][var])}{_stars(r["pvalues"].get(var))}')
            else:
                cells.append('')
        L.append(f'{var.replace("_", chr(92)+"_")} & ' + ' & '.join(cells) + ' \\\\')
        se_cells = []
        for r in results:
            if var in r.get('bse', {}):
                se_cells.append(f'({_fmt(r["bse"][var])})')
            else:
                se_cells.append('')
        L.append(' & ' + ' & '.join(se_cells) + ' \\\\')
    L.append('\\midrule')
    L.append('$N$ & ' + ' & '.join([f'{int(r.get("nobs",0)):,}' for r in results]) + ' \\\\')
    r2 = [_fmt(r.get('rsquared'), 3) for r in results]
    if any(r2): L.append('$R^2$ & ' + ' & '.join(r2) + ' \\\\')
    L.append('\\bottomrule')
    L.append('\\end{tabular}')
    if note:
        L.append('\\\\[0.3em]')
        L.append(f'\\parbox{{\\textwidth}}{{\\small Note. {note}}}')
    L.append('\\end{table}')
    _write(L, output)

    # Export the optional Markdown companion.
    if also_markdown:
        regression_table(models, col_labels=col_labels,
                         output=_markdown_companion(output),
                         caption=caption, label=label, note=note)


# ---------------------------------------------------------------------------
# Descriptive statistics.
# ---------------------------------------------------------------------------

def descriptive_table(df, variables=None, output='figures/TABLE_descriptive.tex',
                      caption='Descriptive statistics', label='tab:descriptive',
                      also_markdown: bool = False):
    """Export descriptive statistics as LaTeX or Markdown."""
    if variables is None:
        variables = df.select_dtypes(include='number').columns.tolist()

    is_md = _is_markdown_output(output)

    if is_md:
        headers = ['Variable', 'Observations', 'Mean', 'SD', 'Minimum', 'Maximum']
        rows = []
        for var in variables:
            col = df[var].dropna()
            rows.append([
                str(var), f'{len(col):,}',
                _fmt(col.mean()), _fmt(col.std()),
                _fmt(col.min()), _fmt(col.max()),
            ])
        L = _md_table(headers, rows, caption=caption, label=label)
        _write(L, output)
        return

    L = []
    L.append('\\begin{table}[htbp]')
    L.append('\\centering')
    L.append(f'\\caption{{{caption}}}')
    L.append(f'\\label{{{label}}}')
    L.append('\\begin{tabular}{lccccc}')
    L.append('\\toprule')
    L.append('Variable & Observations & Mean & SD & Minimum & Maximum \\\\')
    L.append('\\midrule')
    for var in variables:
        col = df[var].dropna()
        dv = str(var).replace('_', '\\_')
        L.append(f'{dv} & {len(col):,} & {_fmt(col.mean())} & {_fmt(col.std())} & {_fmt(col.min())} & {_fmt(col.max())} \\\\')
    L.append('\\bottomrule')
    L.append('\\end{tabular}')
    L.append('\\end{table}')
    _write(L, output)

    if also_markdown:
        descriptive_table(df, variables=variables,
                          output=_markdown_companion(output),
                          caption=caption, label=label)


# ---------------------------------------------------------------------------
# Correlation matrix.
# ---------------------------------------------------------------------------

def correlation_table(df, variables=None, output='figures/TABLE_correlation.tex',
                      caption='Correlation matrix', label='tab:correlation',
                      also_markdown: bool = False):
    """Export the lower-triangular correlation matrix with significance markers."""
    if variables is None:
        variables = df.select_dtypes(include='number').columns.tolist()
    sub = df[variables]
    corr = sub.corr()
    n = len(variables)
    try:
        from scipy import stats as sp
        pvals = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    _, p = sp.pearsonr(sub.iloc[:, i].dropna(), sub.iloc[:, j].dropna())
                    pvals[i, j] = p
    except ImportError:
        pvals = np.ones((n, n))

    is_md = _is_markdown_output(output)
    note = '*, **, and *** indicate significance at 10%, 5%, and 1%, respectively.'

    if is_md:
        short = [f'({i+1})' for i in range(n)]
        headers = [''] + short
        rows = []
        for i in range(n):
            cells = [f'({i+1}) {variables[i]}']
            for j in range(n):
                if j < i:
                    cells.append(f'{corr.iloc[i,j]:.3f}{_stars(pvals[i,j])}')
                elif j == i:
                    cells.append('1.000')
                else:
                    cells.append('')
            rows.append(cells)
        L = _md_table(headers, rows, caption=caption, label=label, note=note)
        _write(L, output)
        return

    L = []
    L.append('\\begin{table}[htbp]')
    L.append('\\centering')
    L.append(f'\\caption{{{caption}}}')
    L.append(f'\\label{{{label}}}')
    L.append('\\begin{tabular}{l' + 'c' * n + '}')
    L.append('\\toprule')
    short = [f'({i+1})' for i in range(n)]
    L.append(' & ' + ' & '.join(short) + ' \\\\')
    L.append('\\midrule')
    for i in range(n):
        dv = str(variables[i]).replace('_', '\\_')
        cells = [f'({i+1}) {dv}']
        for j in range(n):
            if j < i:
                cells.append(f'{corr.iloc[i,j]:.3f}{_stars(pvals[i,j])}')
            elif j == i:
                cells.append('1.000')
            else:
                cells.append('')
        L.append(' & '.join(cells) + ' \\\\')
    L.append('\\bottomrule')
    L.append('\\end{tabular}')
    L.append('\\\\[0.3em]')
    L.append('\\parbox{\\textwidth}{\\small *, **, and *** indicate significance at 10\\%, 5\\%, and 1\\%, respectively.}')
    L.append('\\end{table}')
    _write(L, output)

    if also_markdown:
        correlation_table(df, variables=variables,
                          output=_markdown_companion(output),
                          caption=caption, label=label)
