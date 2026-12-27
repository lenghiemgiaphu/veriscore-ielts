"""Figures and HTML fragments for the dashboard. Pure functions: data in, figure or markup out.

Text, axes and grids carry no color of their own, so they follow the theme the browser shows. The
palette only holds data colors: the app learns about a theme change later than the page does.

Every string that can hold user text goes through ``html.escape`` here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

RUBRIC_NAMES = {
    "tr": "Task response",
    "cc": "Coherence and cohesion",
    "lr": "Lexical resource",
    "gra": "Grammar",
}
GRAY = "#808080"  # reference lines and totals, visible on both surfaces
CHART_CONFIG = {"displayModeBar": False, "responsive": True}


@dataclass(frozen=True)
class Palette:
    surface: str
    blue: str
    orange: str
    aqua: str
    red: str
    blue_rgb: str
    red_rgb: str
    ramp: tuple[str, ...]  # near zero first; every step is readable under ramp_ink
    ramp_ink: str


LIGHT = Palette(
    surface="#ffffff",
    blue="#257de0", orange="#f47230", aqua="#00b894", red="#ec4647",
    blue_rgb="37,125,224", red_rgb="236,70,71",
    ramp=("#ffffff", "#cce3fd", "#84b9f3"), ramp_ink="#191919",
)
DARK = Palette(
    surface="#191919",
    blue="#338ced", orange="#e76624", aqua="#00a888", red="#eb6263",
    blue_rgb="51,140,237", red_rgb="235,98,99",
    ramp=("#191919", "#0e3d7e", "#2370cd"), ramp_ink="#ffffff",
)


def css(palette: Palette) -> str:
    p = palette
    return f"""<style>
:root {{ --vs-muted:color-mix(in srgb, currentColor 68%, transparent); --vs-blue:{p.blue};
  --vs-axis:color-mix(in srgb, currentColor 35%, transparent); --vs-wash:rgba({p.blue_rgb},.16); }}
.vs-badge {{ border-left:4px solid var(--vs-axis); padding:.15rem 0 .15rem .75rem; margin:.25rem 0;
  line-height:1.45; }}
.vs-badge.full {{ border-left-color:var(--vs-blue); }}
.vs-badge span {{ display:block; color:var(--vs-muted); font-size:.9rem; overflow-wrap:anywhere; }}
.vs-band {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:.25rem 1rem; }}
.vs-band strong {{ font-size:3.5rem; line-height:1; font-weight:600; }}
.vs-band span {{ color:var(--vs-muted); }}
.vs-ruler {{ position:relative; height:4.6rem; margin:.5rem .6rem 0; }}
.vs-ruler div {{ position:absolute; box-sizing:border-box; }}
.vs-ruler .line {{ left:0; right:0; top:2.4rem; border-top:1px solid var(--vs-axis); }}
.vs-ruler .tick {{ top:2.4rem; width:1px; height:.35rem; background:var(--vs-axis); }}
.vs-ruler .tick.whole {{ height:.7rem; }}
.vs-ruler .label {{ top:3.2rem; transform:translateX(-50%); font-size:.85rem; line-height:1.2;
  color:var(--vs-muted); font-variant-numeric:tabular-nums; }}
.vs-ruler .range {{ top:1rem; height:1.4rem; background:var(--vs-wash);
  border:2px solid var(--vs-blue); border-bottom:0; }}
.vs-ruler .score {{ top:.45rem; width:4px; height:2.3rem; margin-left:-2px; border-radius:2px;
  background:currentColor; }}
.vs-essay {{ max-width:68ch; white-space:pre-wrap; overflow-wrap:anywhere;
  font-family:Charter,"Iowan Old Style","Palatino Linotype",Georgia,serif;
  font-size:1.06rem; line-height:1.85; }}
.vs-up {{ background:rgba({p.blue_rgb},var(--a)); }}
.vs-down {{ background:rgba({p.red_rgb},var(--a)); border-bottom:2px dotted {p.red}; }}
.vs-num {{ text-decoration-line:underline; text-underline-offset:.25em;
  text-decoration-thickness:2px; font-weight:600; }}
.vs-num.ok {{ text-decoration-style:solid; text-decoration-color:{p.aqua}; }}
.vs-num.no {{ text-decoration-style:wavy; text-decoration-color:{p.orange}; }}
.vs-num sup {{ display:inline-block; margin-left:.1em; line-height:0; font-family:sans-serif; }}
.vs-key {{ display:flex; flex-wrap:wrap; gap:.25rem 1.25rem; color:var(--vs-muted);
  font-size:.9rem; }}
.vs-list {{ margin:0; padding-left:1.2rem; max-width:68ch; overflow-wrap:anywhere; }}
.vs-list li {{ margin:.3rem 0; }}
</style>"""


# --- HTML fragments ----------------------------------------------------------------------------


def badge(label: str, detail: str | None, full: bool) -> str:
    extra = f"<span>{escape(detail)}</span>" if detail else ""
    return f'<div class="vs-badge{" full" if full else ""}">{escape(label)}{extra}</div>'


def bullet_list(items: Sequence[str]) -> str:
    return '<ul class="vs-list">' + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"


def band_ruler(raw: float, rounded: float, interval: tuple[float, float, float] | None) -> str:
    """The rounded band and its place on the 1-9 scale. ``interval`` is (lower, upper, coverage)."""

    def at(band: float) -> str:
        return f"{(band - 1) / 8 * 100:.2f}%"

    if interval:
        lower, upper, coverage = interval
        text = f"{coverage:.0%} interval {lower:.1f} to {upper:.1f}"
        span = f'<div class="range" style="left:{at(lower)};right:calc(100% - {at(upper)})"></div>'
    else:
        text, span = "No interval: it needs a trained model", ""
    ticks = "".join(
        f'<div class="tick{" whole" if band == int(band) else ""}" style="left:{at(band)}"></div>'
        for band in np.arange(1, 9.5, 0.5)
    )
    labels = "".join(
        f'<div class="label" style="left:{at(band)}">{band}</div>' for band in range(1, 10)
    )
    return (
        f'<div class="vs-band"><strong>{rounded:.1f}</strong>'
        f"<span>Overall band, {raw:.2f} before rounding. {text}.</span></div>"
        f'<div class="vs-ruler" role="img" aria-label="Band scale from 1 to 9. Score {raw:.2f}. '
        f'{text}."><div class="line"></div>{ticks}{labels}{span}'
        f'<div class="score" style="left:{at(raw)}"></div></div>'
    )


def marked_essay(
    text: str,
    attributions: Sequence[tuple[int, int, float]] = (),
    numbers: Sequence[tuple[int, int, bool]] = (),
) -> str:
    """The essay with token shading and number marks.

    ``attributions`` holds (start, end, score) and ``numbers`` (start, end, supported), both as
    character spans in ``text``. Spans outside the text are ignored.
    """

    def usable(spans: Sequence[tuple[int, int, Any]]) -> list[tuple[int, int, Any]]:
        return [span for span in spans if 0 <= span[0] < span[1] <= len(text)]

    attributions, numbers = usable(attributions), usable(numbers)
    peak = max((abs(score) for _, _, score in attributions), default=0.0)
    shade: list[float] = [0.0] * len(text)
    for start, end, score in attributions:
        shade[start:end] = [score / peak if peak else 0.0] * (end - start)
    number: list[int] = [-1] * len(text)
    for index, (start, end, _) in enumerate(numbers):
        number[start:end] = [index] * (end - start)

    parts = []
    start = 0
    for end in range(1, len(text) + 1):
        if end < len(text) and (shade[end], number[end]) == (shade[start], number[start]):
            continue
        piece, share, index = escape(text[start:end]), shade[start], number[start]
        if abs(share) >= 0.05:
            kind = "vs-up" if share > 0 else "vs-down"
            alpha = 0.08 + 0.37 * abs(share)
            piece = f'<span class="{kind}" style="--a:{alpha:.2f}">{piece}</span>'
        if index >= 0:
            supported = numbers[index][2]
            hint = "found in the description" if supported else "not found in the description"
            last = end == len(text) or number[end] != index
            sign = "✓" if supported else "?"
            mark = f'<sup aria-label="{hint}">{sign}</sup>' if last else ""
            state = "ok" if supported else "no"
            piece = f'<span class="vs-num {state}" title="{hint}">{piece}{mark}</span>'
        parts.append(piece)
        start = end
    return f'<div class="vs-essay">{"".join(parts)}</div>'


def essay_key(shaded: bool, numbered: bool) -> str:
    items = []
    if shaded:
        items += [
            '<span><span class="vs-up" style="--a:.35">shaded</span> raises the score</span>',
            '<span><span class="vs-down" style="--a:.35">dotted</span> lowers the score</span>',
        ]
    if numbered:
        items += [
            '<span><span class="vs-num ok">12<sup>✓</sup></span> in the description</span>',
            '<span><span class="vs-num no">12<sup>?</sup></span> not in the description</span>',
        ]
    return f'<div class="vs-key">{"".join(items)}</div>' if items else ""


# --- Figures -----------------------------------------------------------------------------------


def _figure(p: Palette, height: int, **layout: Any) -> go.Figure:
    axis = {
        "zeroline": False, "automargin": True, "fixedrange": True,
    }
    figure = go.Figure()
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": 36, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"size": 13},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": {"text": ""}},
        barcornerradius=4,
        bargap=0.4,
        xaxis=axis,
        yaxis=axis,
    )
    return figure.update_layout(**layout)


def _reference(figure: go.Figure, name: str, **position: float) -> None:
    line = {"color": GRAY, "width": 1.5, "dash": "6px,4px"}
    label = {"annotation_text": name, "line": line, "layer": "below"}
    if "x" in position:
        figure.add_vline(x=position["x"], annotation_position="top", **label)
    else:
        figure.add_hline(y=position["y"], annotation_position="top right", **label)


def rubric_radar(scores: dict[str, float], p: Palette) -> go.Figure:
    # The long label sits beside the circle and is cut off on a phone unless it wraps.
    names = [
        f"{name.replace(' and ', '<br>and ')}<br><b>{scores[key]:.1f}</b>"
        for key, name in RUBRIC_NAMES.items()
    ]
    values = [scores[key] for key in RUBRIC_NAMES]
    figure = _figure(p, 320, margin={"l": 80, "r": 80, "t": 50, "b": 50}, showlegend=False)
    figure.add_scatterpolar(
        r=[*values, values[0]], theta=[*names, names[0]], mode="lines+markers", fill="toself",
        fillcolor=f"rgba({p.blue_rgb},.10)", line={"color": p.blue, "width": 2},
        marker={"size": 9, "color": p.blue, "line": {"color": p.surface, "width": 2}},
        hovertemplate="%{theta}<extra></extra>", cliponaxis=False,
    )
    figure.update_polars(
        bgcolor="rgba(0,0,0,0)",
        radialaxis={"range": [1, 9], "tickvals": [3, 5, 7, 9], "angle": 45,
                    "tickangle": 45, "tickfont": {"size": 11}, "gridcolor": "rgba(128,128,128,.3)",
                    "linecolor": "rgba(128,128,128,.3)"},
        angularaxis={"rotation": 90, "direction": "clockwise",
                     "gridcolor": "rgba(128,128,128,.3)", "linecolor": GRAY},
    )
    return figure


def feature_label(name: str) -> str:
    name = name.replace("__x__", " × ").replace("__div__", " ÷ ").replace("__sq", " squared")
    return name.replace("_", " ")


def contribution_waterfall(
    contributions: Sequence[tuple[str, float]], score: float, p: Palette, top: int = 10
) -> go.Figure:
    """From the starting point to the score. The start is the score minus every listed share."""
    ranked = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)
    shown, rest = ranked[:top], ranked[top:]
    if rest:
        shown = [*shown, (f"{len(rest)} other features", sum(value for _, value in rest))]
    names = ["Starting point", *(feature_label(name) for name, _ in shown), "Score"]
    values = [score - sum(value for _, value in shown), *(value for _, value in shown), 0.0]
    texts = [f"{values[0]:.2f}", *(f"{value:+.2f}" for _, value in shown), f"{score:.2f}"]
    figure = _figure(p, 90 + 32 * len(names), showlegend=False)
    figure.add_waterfall(
        orientation="h", y=names, x=values, text=texts, textposition="outside",
        cliponaxis=False,
        measure=["absolute", *["relative"] * len(shown), "total"],
        increasing={"marker": {"color": p.blue}}, decreasing={"marker": {"color": p.red}},
        totals={"marker": {"color": GRAY}}, connector={"line": {"color": GRAY, "width": 1}},
        hovertemplate="%{y}: %{text} bands<extra></extra>",
    )
    running = np.cumsum(values[:-1])
    low, high = min(running.min(), score), max(running.max(), score)
    pad = max(0.15, 0.25 * (high - low))
    figure.update_xaxes(range=[low - pad, high + pad], title_text="Band")
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def horizontal_bars(
    names: Sequence[str], values: Sequence[float], title: str, p: Palette,
    faded: Sequence[bool] | None = None, digits: int = 2,
) -> go.Figure:
    """One measure, first row on top. ``faded`` marks rows with little evidence."""
    faded = faded or [False] * len(names)
    figure = _figure(p, 120 + 32 * len(names), showlegend=False)
    figure.add_bar(
        orientation="h", y=list(names), x=list(values), textposition="outside", cliponaxis=False,
        text=[f"{value:.{digits}f}" for value in values], width=0.55 if len(names) > 1 else 0.3,
        marker={"color": p.blue, "opacity": [0.4 if low else 1.0 for low in faded]},
        hovertemplate="%{y}: %{text}<extra></extra>",
    )
    top = max([*values, 0])
    figure.update_xaxes(range=[0, top * 1.18 if top else 1], title_text=title)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def feature_by_band(means: pd.Series, value: float, band: float, p: Palette) -> go.Figure:
    """Mean of one feature per band, with the chosen band filled and this essay as a line."""
    figure = _figure(p, 180, showlegend=False, margin={"l": 8, "r": 12, "t": 8, "b": 8})
    filled = [p.blue if b == band else p.surface for b in means.index]
    figure.add_scatter(
        x=means.index, y=means.to_numpy(), mode="lines+markers", cliponaxis=False,
        line={"color": p.blue, "width": 2},
        marker={"size": 10, "color": filled, "line": {"color": p.blue, "width": 2}},
        hovertemplate="Band %{x}: mean %{y:.3g}<extra></extra>",
    )
    _reference(figure, "", y=value)
    low, high = min(means.min(), value), max(means.max(), value)
    pad = 0.2 * (high - low) or 0.1 * abs(high) or 1.0
    figure.update_yaxes(range=[low - pad, high + pad], nticks=4)
    figure.update_xaxes(title_text="Band", showgrid=False)
    return figure


def runs_by_track(table: pd.DataFrame, metric: str, title: str, p: Palette) -> go.Figure:
    """``table`` has run, track and the metric column. Track colors are fixed."""
    figure = _figure(p, 110 + 62 * table["run"].nunique(), bargroupgap=0.08, barmode="group")
    for track, color in (("A", p.blue), ("B", p.orange)):
        rows = table[(table["track"] == track) & table[metric].notna()]
        if len(rows):
            name = f"Track {track}, {'seen' if track == 'A' else 'unseen'} prompts"
            figure.add_bar(
                orientation="h", name=name, y=rows["run"], x=rows[metric], cliponaxis=False,
                marker={"color": color}, textposition="outside",
                text=[f"{value:.3f}" for value in rows[metric]],
                hovertemplate=f"%{{y}}, track {track}: %{{text}}<extra></extra>",
            )
    figure.update_layout(showlegend=True)
    low, high = min(0.0, table[metric].min()), max(0.0, table[metric].max())
    figure.update_xaxes(title_text=title, range=[low * 1.2, high * 1.2 or 1])
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def comparison_forest(table: pd.DataFrame, p: Palette) -> go.Figure:
    """``table`` has label, difference, lower and upper."""
    figure = _figure(p, 110 + 34 * len(table), showlegend=False)
    figure.add_scatter(
        x=table["difference"], y=table["label"], mode="markers", cliponaxis=False,
        marker={"size": 10, "color": p.blue, "line": {"color": p.surface, "width": 2}},
        error_x={"type": "data", "symmetric": False, "color": p.blue, "thickness": 2, "width": 5,
                 "array": table["upper"] - table["difference"],
                 "arrayminus": table["difference"] - table["lower"]},
        customdata=table[["lower", "upper"]],
        hovertemplate="%{y}: %{x:+.3f} (%{customdata[0]:+.3f} to %{customdata[1]:+.3f})"
                      "<extra></extra>",
    )
    _reference(figure, "No difference 0", x=0.0)
    figure.update_xaxes(title_text="Change in MAE, bands (left is better)")
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def reliability(curves: dict[str, pd.DataFrame], p: Palette) -> go.Figure:
    figure = _figure(p, 360, showlegend=len(curves) > 1)
    figure.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines", showlegend=False, hoverinfo="skip",
        line={"color": GRAY, "width": 1.5, "dash": "6px,4px"},
    )
    figure.add_annotation(
        x=0.98, y=0.04, text="Dashed: perfect calibration", showarrow=False, xanchor="right",
    )
    colors = (p.blue, p.orange, p.aqua)
    for (name, rows), color in zip(curves.items(), colors, strict=False):
        figure.add_scatter(
            x=rows["mean_predicted"], y=rows["observed"], mode="lines+markers", name=name,
            line={"color": color, "width": 2}, customdata=rows["n"], cliponaxis=False,
            marker={"size": 9, "color": color, "line": {"color": p.surface, "width": 2}},
            hovertemplate="predicted %{x:.2f}, observed %{y:.2f}, n = %{customdata}<extra></extra>",
        )
    figure.update_xaxes(range=[0, 1], title_text="Predicted probability")
    figure.update_yaxes(range=[0, 1], title_text="Observed share")
    return figure


def residuals_by_band(predictions: pd.DataFrame, p: Palette) -> go.Figure:
    figure = _figure(p, 360, showlegend=False)
    for band, rows in predictions.groupby("overall"):
        figure.add_box(
            y=rows["raw"] - rows["overall"], name=f"{band:.1f}", boxpoints="outliers", width=0.5,
            marker={"color": p.blue, "size": 5}, line={"color": p.blue, "width": 2},
            fillcolor=f"rgba({p.blue_rgb},.10)",
        )
    _reference(figure, "", y=0.0)
    figure.update_xaxes(type="category", title_text="True band", showgrid=False)
    figure.update_yaxes(title_text="Prediction minus truth, bands")
    return figure


def coverage_bars(table: pd.DataFrame, nominal: float, p: Palette) -> go.Figure:
    """``table`` has label and coverage."""
    figure = _figure(p, 320, showlegend=False)
    figure.add_bar(
        x=table["label"], y=table["coverage"], marker={"color": p.blue}, width=0.28,
        text=[f"{value:.0%}" for value in table["coverage"]], textposition="inside",
        insidetextanchor="start", textfont={"color": "#ffffff"}, textangle=0,
        hovertemplate="%{x}: %{text}<extra></extra>",
    )
    _reference(figure, "", y=nominal)
    figure.update_yaxes(
        range=[0, 1.05], tickformat=".0%",
        title_text=f"Labels inside the interval (target {nominal:.0%})",
    )
    figure.update_xaxes(showgrid=False)
    return figure


def confusion(predictions: pd.DataFrame, p: Palette) -> go.Figure:
    both = pd.concat([predictions["overall"], predictions["rounded"]])
    bands = np.arange(both.min(), both.max() + 0.25, 0.5)
    counts = (
        pd.crosstab(predictions["overall"], predictions["rounded"])
        .reindex(index=bands, columns=bands, fill_value=0)
        .to_numpy()
    )
    labels = [f"{band:.1f}" for band in bands]
    figure = _figure(p, max(320, 100 + 28 * len(bands)), showlegend=False)
    figure.add_heatmap(
        # Empty cells are not drawn, so they show the page in any theme.
        z=np.where(counts > 0, counts, np.nan), zmin=0, x=labels, y=labels, xgap=2, ygap=2,
        showscale=False,
        colorscale=[[i / (len(p.ramp) - 1), color] for i, color in enumerate(p.ramp)],
        text=np.where(counts > 0, counts.astype(str), ""), texttemplate="%{text}",
        textfont={"color": p.ramp_ink},
        hovertemplate="true %{y}, predicted %{x}: %{z} essays<extra></extra>",
    )
    figure.update_xaxes(type="category", title_text="Predicted band", showgrid=False)
    figure.update_yaxes(type="category", title_text="True band", showgrid=False)
    return figure
