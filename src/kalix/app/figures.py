"""Pure Plotly figure builders (no Dash, no I/O) so they can be unit-tested."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ["#2a6fdb", "#e07b39", "#2e9e6a", "#b4489c", "#7d6b3a", "#d64545", "#3fa7b5"]
SCENARIO_COLOR = "rgba(42, 111, 219, 0.18)"
DISCHARGE_COLOR = "#2e9e6a"


@dataclass(frozen=True)
class SeriesView:
    alias: str
    label: str
    unit: str


def empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper", font={"size": 14}
    )
    figure.update_layout(
        xaxis={"visible": False}, yaxis={"visible": False}, template="plotly_white", height=360
    )
    return figure


def timeseries_figure(
    frame: pd.DataFrame,
    series: Sequence[SeriesView],
    *,
    mark_quality: set[str] | None = None,
    title: str | None = None,
) -> go.Figure:
    """One subplot per unit with a shared time axis; missing days break the lines.

    If ``frame`` has ``<alias>_quality`` columns, the original quality code is shown
    on hover; ``mark_quality`` adds markers on days whose code is in that set.
    """
    if frame.empty or not series:
        return empty_figure("Keine Daten für die Auswahl.")
    units = list(dict.fromkeys(view.unit for view in series))
    figure = make_subplots(
        rows=len(units),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[f"[{unit}]" for unit in units],
    )
    for position, view in enumerate(series):
        row = units.index(view.unit) + 1
        color = PALETTE[position % len(PALETTE)]
        values = frame[view.alias]
        quality_column = f"{view.alias}_quality"
        has_quality = quality_column in frame.columns
        quality = (
            frame[quality_column].astype(object).where(frame[quality_column].notna(), "–")
            if has_quality
            else pd.Series("–", index=frame.index)
        )
        figure.add_trace(
            go.Scattergl(
                x=frame.index,
                y=values,
                mode="lines",
                name=view.label,
                line={"color": color, "width": 1.2},
                connectgaps=False,
                customdata=np.asarray(quality, dtype=object).reshape(-1, 1),
                hovertemplate=(
                    "%{x|%Y-%m-%d}<br>%{y:.2f} " + view.unit + "<br>Qualität: %{customdata[0]}"
                    "<extra>" + view.label + "</extra>"
                ),
            ),
            row=row,
            col=1,
        )
        if mark_quality and has_quality:
            flagged = frame[quality_column].isin(mark_quality) & values.notna()
            if flagged.any():
                figure.add_trace(
                    go.Scattergl(
                        x=frame.index[flagged],
                        y=values[flagged],
                        mode="markers",
                        name=f"{view.label} ({'/'.join(sorted(mark_quality))})",
                        marker={"color": color, "size": 5, "symbol": "x"},
                        hoverinfo="skip",
                        legendgroup=view.alias,
                    ),
                    row=row,
                    col=1,
                )
    figure.update_layout(
        template="plotly_white",
        height=max(380, 260 * len(units)),
        title=title,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.12},
        margin={"l": 60, "r": 20, "t": 50, "b": 40},
    )
    figure.update_xaxes(rangeslider={"visible": False})
    return figure


def snow_figure(
    frame: pd.DataFrame,
    zone_labels: dict[str, str],
    *,
    discharge_column: str | None = None,
    discharge_label: str = "Abfluss",
) -> go.Figure:
    """Scenario band, central combined SWE, per-zone SWE, and observed discharge."""
    if frame.empty:
        return empty_figure("Keine Modellergebnisse.")
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["scenario_swe_max_mm"],
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["scenario_swe_min_mm"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=SCENARIO_COLOR,
            name="Szenario-Spannweite",
            hovertemplate="%{x|%Y-%m-%d}<br>min %{y:.0f} mm<extra>Szenarien</extra>",
        )
    )
    for position, (zone, label) in enumerate(zone_labels.items(), start=1):
        column = f"{zone}_swe_mm"
        if column in frame:
            figure.add_trace(
                go.Scatter(
                    x=frame.index,
                    y=frame[column],
                    mode="lines",
                    name=f"SWE {label}",
                    line={"color": PALETTE[position % len(PALETTE)], "width": 1, "dash": "dot"},
                    hovertemplate="%{y:.0f} mm",
                )
            )
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["combined_swe_mm"],
            mode="lines",
            name="SWE zentral (gewichtet)",
            line={"color": PALETTE[0], "width": 2.5},
            hovertemplate="%{y:.0f} mm",
        )
    )
    if discharge_column and discharge_column in frame:
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[discharge_column],
                mode="lines",
                name=discharge_label,
                line={"color": DISCHARGE_COLOR, "width": 1.5},
                connectgaps=False,
                hovertemplate="%{y:.1f} m³/s",
            ),
            secondary_y=True,
        )
        figure.update_yaxes(title_text="Abfluss [m³/s]", secondary_y=True, showgrid=False)
    figure.update_yaxes(
        title_text="Schneewasseräquivalent [mm]", secondary_y=False, rangemode="tozero"
    )
    figure.update_layout(
        template="plotly_white",
        height=520,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.15},
        margin={"l": 60, "r": 60, "t": 30, "b": 40},
    )
    return figure


def coverage_figure(yearly: pd.DataFrame, labels: dict[str, str]) -> go.Figure:
    """Heatmap of yearly completeness (share of days with values) per series."""
    if yearly.empty:
        return empty_figure("Noch keine Daten – bitte synchronisieren.")
    columns = list(yearly.columns)
    figure = go.Figure(
        go.Heatmap(
            z=(yearly[columns].T.to_numpy() * 100),
            x=yearly.index.year,
            y=[labels.get(column, column) for column in columns],
            zmin=0,
            zmax=100,
            colorscale=[[0, "#d64545"], [0.9, "#f2c14e"], [1, "#2e9e6a"]],
            colorbar={"title": "% Tage"},
            hovertemplate="%{y}<br>%{x}: %{z:.1f} % der Tage<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=140 + 45 * len(columns),
        margin={"l": 220, "r": 20, "t": 20, "b": 40},
    )
    return figure


def _station_hover(record: dict) -> str:
    lines = [f"<b>{record['name']}</b>", f"ID {record['station_id']}"]
    if record.get("elevation_m") is not None:
        lines.append(f"Höhe {record['elevation_m']:.1f} m ü. M.")
    if record.get("catchment_name"):
        lines.append(f"Einzugsgebiet {record['catchment_name']}")
    return "<br>".join(lines)


def station_map_figure(records: Sequence[dict]) -> go.Figure:
    """Map of stations that have coordinates (OpenStreetMap base layer, no token needed)."""
    located = [
        record
        for record in records
        if record.get("latitude") is not None and record.get("longitude") is not None
    ]
    if not located:
        return empty_figure("Keine Stationskoordinaten – bitte synchronisieren.")
    latitudes = [record["latitude"] for record in located]
    longitudes = [record["longitude"] for record in located]
    figure = go.Figure(
        go.Scattermap(
            lat=latitudes,
            lon=longitudes,
            mode="markers+text",
            text=[record["name"] for record in located],
            textposition="top right",
            hovertext=[_station_hover(record) for record in located],
            hoverinfo="text",
            marker={"size": 14, "color": PALETTE[0]},
        )
    )
    figure.update_layout(
        map={
            "style": "open-street-map",
            "center": {
                "lat": sum(latitudes) / len(latitudes),
                "lon": sum(longitudes) / len(longitudes),
            },
            "zoom": 6,
        },
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=380,
        showlegend=False,
    )
    return figure
