"""Data and sync page: catalog, coverage, ingest history, and a sync button."""

from __future__ import annotations

import pandas as pd
from dash import Dash, Input, Output, State, dcc, html

from kalix.app.figures import coverage_figure, station_map_figure
from kalix.context import AppContext
from kalix.services import coverage_tables, sync_and_prepare


def _date(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def _datetime(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")


def _text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value)


def _int(value) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def _number(value, decimals: int) -> str:
    return "" if value is None or pd.isna(value) else f"{float(value):.{decimals}f}"


def _yes_no(value) -> str:
    return "" if value is None or pd.isna(value) else ("Yes" if value else "No")


def _optional(value):
    return None if value is None or pd.isna(value) else value


def _station_category(categories: set[str]) -> str:
    """ "weather", "river", or "mixed" when a station measures both kinds."""
    return categories.pop() if len(categories) == 1 else "mixed"


def station_records(context: AppContext) -> list[dict]:
    """One record per configured station, with raw values for the table and the map."""
    parameters: dict[tuple[str, str], list[str]] = {}
    categories: dict[tuple[str, str], set[str]] = {}
    for spec in context.catalog.series:
        key = (spec.provider, spec.station_id)
        parameters.setdefault(key, []).append(spec.info.label)
        categories.setdefault(key, set()).add(spec.info.category)
    stored = {
        (row["provider"], row["station_id"]): row
        for row in context.store.stations().to_dict("records")
    }
    records = []
    for key, labels in parameters.items():
        row = stored.get(key, {})
        records.append(
            {
                "station_id": key[1],
                "name": _text(row.get("name")) or key[1],
                "latitude": _optional(row.get("latitude")),
                "longitude": _optional(row.get("longitude")),
                "elevation_m": _optional(row.get("elevation_m")),
                "measuring_height_m": _optional(row.get("measuring_height_m")),
                "owner": _text(row.get("owner")),
                "network": _text(row.get("network")),
                "active": _optional(row.get("active")),
                "first_observation": _optional(row.get("first_observation")),
                "last_observation": _optional(row.get("last_observation")),
                "catchment_name": _text(row.get("catchment_name")),
                "catchment_area_km2": _optional(row.get("catchment_area_km2")),
                "parameters": ", ".join(labels),
                "category": _station_category(categories[key]),
            }
        )
    return records


def station_rows(records: list[dict]) -> list[dict]:
    return [
        {
            "Station": record["name"],
            "ID": record["station_id"],
            "Latitude": _number(record["latitude"], 4),
            "Longitude": _number(record["longitude"], 4),
            "Elevation (m a.s.l.)": _number(record["elevation_m"], 1),
            "Measuring height (m)": _number(record["measuring_height_m"], 1),
            "Operator": record["owner"],
            "Network": record["network"],
            "Active": _yes_no(record["active"]),
            "From": _date(record["first_observation"]),
            "To": _date(record["last_observation"]),
            "Catchment": record["catchment_name"],
            "Area (km²)": _number(record["catchment_area_km2"], 1),
            "Parameters": record["parameters"],
        }
        for record in records
    ]


def refresh_stations(context: AppContext):
    records = station_records(context)
    catchments = list(context.store.catchments().values())
    return html_table(station_rows(records)), station_map_figure(records, catchments)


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
                "Series": record["label"],
                "Station": _text(record["station_name"]) or record["station_id"],
                "Unit": record["unit"],
                "From": _date(record["first_date"]),
                "To": _date(record["last_date"]),
                "Values": _int(record["values"]),
                "Missing days": _int(info.get("missing_days")),
                "Gaps": _int(info.get("gaps")),
                "Last full sync": _datetime(record["last_full_sync"]),
                "Last checked": _datetime(record["last_checked"]),
                "Error": _text(record["last_error"]),
            }
        )
    return rows


def ingest_rows(context: AppContext, limit: int = 30) -> list[dict]:
    history = context.store.ingest_history(limit)
    return [
        {
            "ID": int(row["ingest_id"]),
            "Series": row["series_id"],
            "Period": row["period"],
            "Fetched (UTC)": _datetime(row["fetched_at"]),
            "Status": row["status"],
            "New": int(row["inserted"]),
            "Changed": int(row["updated"]),
            "Unchanged": int(row["unchanged"]),
            "SHA-256": str(row["sha256"])[:12],
            "Error": _text(row["error"]),
        }
        for row in history.to_dict("records")
    ]


def html_table(rows: list[dict]) -> html.Div:
    if not rows:
        return html.Div("No entries.", className="hint")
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
                    html.Button("Sync now", id="data-sync", className="primary"),
                    dcc.Checklist(
                        id="data-archive",
                        options=[{"label": "Reload checked archive", "value": "archive"}],
                        value=[],
                    ),
                ],
            ),
            dcc.Loading(html.Pre(id="data-sync-output", className="log")),
            html.H3("Stations"),
            html.Div(id="data-stations"),
            dcc.Graph(id="data-stations-map"),
            html.H3("Time series"),
            html.Div(id="data-series"),
            html.H3("Yearly completeness"),
            dcc.Graph(id="data-coverage"),
            html.H3("Fetch history"),
            html.Div(id="data-ingests"),
            dcc.Store(id="data-refresh", data=0),
        ],
    )


def run_sync(context: AppContext, archive: bool) -> str:
    reports, prepared = sync_and_prepare(context, context.catalog.series, force_full=archive)
    lines = [report.summary() for report in reports]
    inserted = sum(report.inserted for report in reports)
    updated = sum(report.updated for report in reports)
    lines.append(f"Total: {inserted} new, {updated} changed.")
    lines += [f"Prepared: {item.summary()}" for item in prepared]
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
        Output("data-stations", "children"),
        Output("data-stations-map", "figure"),
        Input("data-refresh", "data"),
    )
    def _stations(_counter):
        return refresh_stations(context)

    @app.callback(
        Output("data-series", "children"),
        Output("data-coverage", "figure"),
        Output("data-ingests", "children"),
        Input("data-refresh", "data"),
    )
    def _refresh(_counter):
        series, coverage, ingests = refresh(context)
        return html_table(series), coverage, html_table(ingests)
