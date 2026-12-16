"""Data and sync page: catalog, coverage, ingest history, and a sync button."""

from __future__ import annotations

import pandas as pd
from dash import Dash, Input, Output, State, dcc, html

from kalix.app.figures import coverage_figure
from kalix.context import AppContext
from kalix.services import coverage_tables


def _date(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def _datetime(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")


def _text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value)


def _int(value) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def series_rows(context: AppContext) -> list[dict]:
    table = context.store.series_table()
    summary, _ = coverage_tables(context)
    gaps = summary.set_index("column") if not summary.empty else pd.DataFrame()
    rows = []
    for record in table.to_dict("records"):
        alias = record["alias"]
        info = gaps.loc[alias].to_dict() if alias in gaps.index else {}
        rows.append(
            {
                "Reihe": record["label"],
                "Station": _text(record["station_name"]) or record["station_id"],
                "Einheit": record["unit"],
                "Von": _date(record["first_date"]),
                "Bis": _date(record["last_date"]),
                "Werte": _int(record["values"]),
                "Fehltage": _int(info.get("missing_days")),
                "Lücken": _int(info.get("gaps")),
                "Letzter Voll-Sync": _datetime(record["last_full_sync"]),
                "Letzte Prüfung": _datetime(record["last_checked"]),
                "Fehler": _text(record["last_error"]),
            }
        )
    return rows


def ingest_rows(context: AppContext, limit: int = 30) -> list[dict]:
    history = context.store.ingest_history(limit)
    return [
        {
            "ID": int(row["ingest_id"]),
            "Reihe": row["series_id"],
            "Periode": row["period"],
            "Abgerufen (UTC)": _datetime(row["fetched_at"]),
            "Status": row["status"],
            "Neu": int(row["inserted"]),
            "Geändert": int(row["updated"]),
            "Unverändert": int(row["unchanged"]),
            "SHA-256": str(row["sha256"])[:12],
            "Fehler": _text(row["error"]),
        }
        for row in history.to_dict("records")
    ]


def html_table(rows: list[dict]) -> html.Div:
    if not rows:
        return html.Div("Keine Einträge.", className="hint")
    columns = list(rows[0])
    return html.Div(
        className="table-wrap",
        children=html.Table(
            [
                html.Thead(html.Tr([html.Th(column) for column in columns])),
                html.Tbody([html.Tr([html.Td(row[column]) for column in columns]) for row in rows]),
            ]
        ),
    )


def layout(_context: AppContext) -> html.Div:
    return html.Div(
        className="page single",
        children=[
            html.Div(
                className="row",
                children=[
                    html.Button("Jetzt synchronisieren", id="data-sync", className="primary"),
                    dcc.Checklist(
                        id="data-archive",
                        options=[{"label": "Geprüftes Archiv neu laden", "value": "archive"}],
                        value=[],
                    ),
                ],
            ),
            dcc.Loading(html.Pre(id="data-sync-output", className="log")),
            html.H3("Zeitreihen"),
            html.Div(id="data-series"),
            html.H3("Jährliche Vollständigkeit"),
            dcc.Graph(id="data-coverage"),
            html.H3("Abruf-Historie"),
            html.Div(id="data-ingests"),
            dcc.Store(id="data-refresh", data=0),
        ],
    )


def run_sync(context: AppContext, archive: bool) -> str:
    reports = context.sync.sync(context.catalog.series, force_full=archive)
    lines = [report.summary() for report in reports]
    inserted = sum(report.inserted for report in reports)
    updated = sum(report.updated for report in reports)
    lines.append(f"Gesamt: {inserted} neu, {updated} geändert.")
    return "\n".join(lines)


def refresh(context: AppContext):
    labels = {spec.alias: spec.display_label for spec in context.catalog.series}
    _, yearly = coverage_tables(context)
    return series_rows(context), coverage_figure(yearly, labels), ingest_rows(context)


def register(app: Dash, context: AppContext) -> None:
    @app.callback(
        Output("data-sync-output", "children"),
        Output("data-refresh", "data"),
        Input("data-sync", "n_clicks"),
        State("data-archive", "value"),
        State("data-refresh", "data"),
        prevent_initial_call=True,
    )
    def _sync(_clicks, archive, counter):
        return run_sync(context, bool(archive)), (counter or 0) + 1

    @app.callback(
        Output("data-series", "children"),
        Output("data-coverage", "figure"),
        Output("data-ingests", "children"),
        Input("data-refresh", "data"),
    )
    def _refresh(_counter):
        series, coverage, ingests = refresh(context)
        return html_table(series), coverage, html_table(ingests)
