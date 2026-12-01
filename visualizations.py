"""Interactive diagrams for result-count overlaps; no publication records required."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scopus_sensitivity import exclusive_regions


def euler_figure(inclusive: dict[str, int]):
    """Eunoia-based area-proportional approximation; only for 2-3 sets."""
    import eunoia as eu

    n = len([k for k in inclusive if '&' not in k])
    if n not in (2, 3):
        raise ValueError('Euler plots are offered for two or three terms')
    fit = eu.euler(inclusive, input='inclusive', shape='ellipse', seed=42)
    fig = fit.plot_plotly()
    fig.update_layout(title='Euler diagram (approximate areas)', margin=dict(l=25, r=25, t=45, b=25))
    return fig, fit.diag_error


def upset_figure(inclusive: dict[str, int], top_k: int = 30):
    """A plotly UpSet-style diagram of exact, mutually exclusive intersections.

    A vertical matrix shows which sets are present in each exclusive region;
    bars show the corresponding document counts.
    """
    regions = exclusive_regions(inclusive)
    ordered = sorted(regions.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    letters = sorted(k for k in inclusive if '&' not in k)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.035, row_heights=[0.72, 0.28])
    inds = list(range(len(ordered)))
    labels = [key for key, _ in ordered]
    values = [count for _, count in ordered]
    fig.add_trace(go.Bar(x=inds, y=values, customdata=labels,
                         hovertemplate='%{customdata}<br>Exact documents: %{y:,}<extra></extra>',
                         name='Exact region'), row=1, col=1)
    for x, (key, _) in enumerate(ordered):
        present = set(key.split('&'))
        yvals = [i for i, letter in enumerate(letters) if letter in present]
        if len(yvals) > 1:
            fig.add_trace(go.Scatter(x=[x] * len(yvals), y=yvals, mode='lines',
                                     line=dict(color='#62758b', width=2),
                                     hoverinfo='skip', showlegend=False), row=2, col=1)
    xvals, yvals, colors, hover = [], [], [], []
    for x, (key, count) in enumerate(ordered):
        present = set(key.split('&'))
        for y, letter in enumerate(letters):
            xvals.append(x)
            yvals.append(y)
            colors.append('#20729e' if letter in present else '#d5dbe1')
            hover.append(f'{key}: {count:,} exact documents')
    fig.add_trace(go.Scatter(x=xvals, y=yvals, mode='markers',
                             marker=dict(size=11, color=colors),
                             text=hover, hovertemplate='%{text}<extra></extra>',
                             showlegend=False), row=2, col=1)
    fig.update_yaxes(title_text='Exact results', row=1, col=1)
    fig.update_yaxes(tickmode='array', tickvals=list(range(len(letters))),
                     ticktext=letters, autorange='reversed', row=2, col=1)
    fig.update_xaxes(tickmode='array', tickvals=inds, ticktext=labels,
                     tickangle=-60, row=2, col=1)
    fig.update_layout(height=550, bargap=0.18, showlegend=False,
                      margin=dict(l=35, r=10, t=25, b=65),
                      title=f'UpSet intersections (top {len(ordered)} exact regions)')
    return fig, regions
