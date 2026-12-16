"""Chart viewer: pick series, period, and resolution."""

from __future__ import annotations

import pandas as pd
from dash import Dash, Input, Output, dcc, html

from kalix.app.figures import SeriesView, empty_figure, timeseries_figure
from kalix.context import AppContext
from kalix.services import view_frame

RESOLUTIONS = [
    {"label": "Tag", "value": "D"},
    {"label": "Woche", "value": "W"},
    {"label": "Monat", "value": "M"},
    {"label": "Jahr", "value": "Y"},
]


def layout(context: AppContext) -> html.Div:
    specs = context.catalog.series
    today = pd.Timestamp.today().normalize()
    return html.Div(
        className="page",
        children=[
            html.Div(
                className="controls",
                children=[
                    html.Label("Zeitreihen"),
                    dcc.Checklist(
                        id="viewer-series",
                        options=[{"label": s.display_label, "value": s.series_id} for s in specs],
                        value=[s.series_id for s in specs],
                        labelStyle={"display": "block"},
                    ),
                    html.Label("Zeitraum"),
                    dcc.DatePickerRange(
                        id="viewer-period",
                        start_date=(today - pd.DateOffset(years=3)).date().isoformat(),
                        end_date=today.date().isoformat(),
                        display_format="YYYY-MM-DD",
                    ),
                    html.Label("Auflösung"),
                    dcc.RadioItems(
                        id="viewer-resolution", options=RESOLUTIONS, value="D", inline=True
                    ),
                    html.Small(
                        "Aggregierte Werte nur bei vollständigen Perioden; "
                        "Lücken bleiben sichtbar.",
                        className="hint",
                    ),
                    dcc.Checklist(
                        id="viewer-quality",
                        options=[{"label": "Nicht geprüfte Werte markieren", "value": "mark"}],
                        value=[],
                    ),
                ],
            ),
            html.Div(
                className="output",
                children=dcc.Loading(dcc.Graph(id="viewer-graph", figure=empty_figure("Lade…"))),
            ),
        ],
    )


def update_viewer(
    context: AppContext,
    series_ids: list[str] | None,
    start: str | None,
    end: str | None,
    resolution: str,
    quality_options: list[str] | None,
):
    if not series_ids:
        return empty_figure("Bitte mindestens eine Zeitreihe auswählen.")
    specs = [context.catalog.by_id(series_id) for series_id in series_ids]
    frame = view_frame(context, specs, start, end, resolution)
    if frame.empty or frame[[spec.alias for spec in specs]].isna().all().all():
        return empty_figure("Keine Daten im Zeitraum – ggf. unter „Daten & Sync“ synchronisieren.")
    views = [SeriesView(spec.alias, spec.display_label, spec.info.unit) for spec in specs]
    # Original codes that are not "controlled and approved" (G) at SMHI.
    mark = {"Y", "O"} if quality_options and "mark" in quality_options else None
    return timeseries_figure(frame, views, mark_quality=mark)


def register(app: Dash, context: AppContext) -> None:
    @app.callback(
        Output("viewer-graph", "figure"),
        Input("viewer-series", "value"),
        Input("viewer-period", "start_date"),
        Input("viewer-period", "end_date"),
        Input("viewer-resolution", "value"),
        Input("viewer-quality", "value"),
    )
    def _update(series_ids, start, end, resolution, quality):
        return update_viewer(context, series_ids, start, end, resolution, quality)
