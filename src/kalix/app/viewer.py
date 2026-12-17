"""Chart viewer: pick series and period."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
from dash import ALL, Dash, Input, Output, ctx, dcc, html
from dash.exceptions import PreventUpdate

from kalix.app.figures import SeriesView, empty_figure, timeseries_figure
from kalix.context import AppContext
from kalix.services import view_frame

WINTERS = 5


@dataclass(frozen=True)
class WinterPreset:
    label: str
    start: str  # ISO date: 1 October
    end: str  # ISO date: 31 July of the following year


def winter_presets(today: date | None = None, count: int = WINTERS) -> list[WinterPreset]:
    """The current winter (possibly still building up), then the ``count`` before it.

    A winter runs 1 Oct – 31 Jul. From August on, the winter starting that October is
    the current one; before August it is the winter that started last October.
    Newest first; the current winter is labeled "(laufend)" while it is running.
    """
    today = today or date.today()
    current = today.year if (today.month, today.day) >= (8, 1) else today.year - 1
    presets = []
    for start_year in range(current, current - count - 1, -1):
        end_year = start_year + 1
        start, end = date(start_year, 10, 1), date(end_year, 7, 31)
        running = start <= today <= end and start_year == current
        presets.append(
            WinterPreset(
                label=f"Winter {start_year}/{str(end_year)[-2:]}"
                + (" (laufend)" if running else ""),
                start=start.isoformat(),
                end=end.isoformat(),
            )
        )
    return presets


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
                    html.Div(
                        className="row",
                        children=[
                            html.Button(
                                preset.label,
                                id={"type": "viewer-winter", "index": index},
                                n_clicks=0,
                            )
                            for index, preset in enumerate(winter_presets(today.date()))
                        ],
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
):
    if not series_ids:
        return empty_figure("Bitte mindestens eine Zeitreihe auswählen.")
    specs = [context.catalog.by_id(series_id) for series_id in series_ids]
    frame = view_frame(context, specs, start, end)
    if frame.empty or frame[[spec.alias for spec in specs]].isna().all().all():
        return empty_figure("Keine Daten im Zeitraum – ggf. unter „Daten & Sync“ synchronisieren.")
    views = [SeriesView(spec.alias, spec.display_label, spec.info.unit) for spec in specs]
    return timeseries_figure(frame, views)


def register(app: Dash, context: AppContext) -> None:
    @app.callback(
        Output("viewer-period", "start_date"),
        Output("viewer-period", "end_date"),
        Input({"type": "viewer-winter", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _winter(_clicks):
        if not isinstance(ctx.triggered_id, dict):
            raise PreventUpdate
        preset = winter_presets()[ctx.triggered_id["index"]]
        return preset.start, preset.end

    @app.callback(
        Output("viewer-graph", "figure"),
        Input("viewer-series", "value"),
        Input("viewer-period", "start_date"),
        Input("viewer-period", "end_date"),
    )
    def _update(series_ids, start, end):
        return update_viewer(context, series_ids, start, end)
