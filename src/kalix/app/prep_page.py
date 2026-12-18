"""Data-preparation tab: how each temperature day was obtained, gaps, and the regression fits."""

from __future__ import annotations

import pandas as pd
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from kalix.analysis.preparation import MONTH_NAMES
from kalix.app.data_page import html_table
from kalix.app.figures import (
    SeriesView,
    coverage_figure,
    empty_figure,
    gap_figure,
    preparation_figure,
)
from kalix.context import AppContext
from kalix.core.config import PreparationConfig
from kalix.services import (
    coverage_tables,
    current_window,
    gap_detail_frame,
    preparation_gaps,
    preparation_source,
    prepare_all,
    windowed_coverage,
)


def _date(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def _number(value, decimals: int) -> str:
    return "" if value is None or pd.isna(value) else f"{float(value):.{decimals}f}"


def _int(value) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def settings_text(config: PreparationConfig) -> str:
    return (
        f"Interpolation bis {config.max_interp_days} Tage · Regression je Monat: mindestens "
        f"{config.min_overlap_days} gemeinsame Tage, R² ≥ {config.min_r2:g}"
    )


def summary_rows(context: AppContext) -> list[dict]:
    """One row per prepared series; series without a preparation yet show dashes."""
    config = context.catalog.preparation
    stored = {
        row["series_id"]: row for row in context.store.preparation_summary().to_dict("records")
    }
    rows = []
    for target_alias, donor_alias in config.donors:
        target = context.catalog.by_alias(target_alias)
        row = stored.get(target.series_id, {})
        rows.append(
            {
                "Reihe": target.display_label,
                "Donor": context.catalog.by_alias(donor_alias).display_label,
                "Beobachtet": _int(row.get("observed_days")) if row else "–",
                "Interpoliert": _int(row.get("interpolated_days")) if row else "–",
                "Regressiert": _int(row.get("regression_days")) if row else "–",
                "Ohne Wert": _int(row.get("missing_days")) if row else "–",
                "Holdout-Paare": _int(row.get("holdout_pairs")) if row else "–",
                "Holdout-Bias (°C)": _number(row.get("holdout_bias"), 2) if row else "–",
                "Holdout-RMSE (°C)": _number(row.get("holdout_rmse"), 2) if row else "–",
                "Aufbereitet (UTC)": (
                    pd.Timestamp(row["prepared_at"]).strftime("%Y-%m-%d %H:%M") if row else "–"
                ),
            }
        )
    return rows


def gap_rows(context: AppContext, alias: str) -> list[dict]:
    gaps = preparation_gaps(context, alias)
    return [
        {
            "Von": _date(row["start"]),
            "Bis": _date(row["end"]),
            "Tage": int(row["days"]),
            "Regression": int(row["regression"]),
            "Interpolation": int(row["interpolated"]),
            "Ohne Wert": int(row["unfilled"]),
            "Ergebnis": row["outcome"],
        }
        for row in gaps.to_dict("records")
    ]


def fit_rows(context: AppContext, alias: str) -> list[dict]:
    spec = context.catalog.by_alias(alias)
    fits = context.store.preparation_fits()
    fits = fits.loc[fits["series_id"] == spec.series_id]
    donor = context.catalog.by_alias(context.catalog.preparation.donor_for(alias)).display_label
    rows = []
    for fit in fits.to_dict("records"):
        status = "akzeptiert" if fit["accepted"] else f"abgelehnt: {fit['reason'] or ''}"
        rows.append(
            {
                "Monat": MONTH_NAMES[int(fit["month"]) - 1],
                "Donor": donor,
                "Paare": int(fit["pairs"]),
                "R²": _number(fit["r2"], 3),
                "Steigung": _number(fit["slope"], 3),
                "Achsenabschnitt (°C)": _number(fit["intercept"], 2),
                "Restabw. (°C)": _number(fit["residual_sd"], 2),
                "Status": status,
            }
        )
    return rows


def run_preparation(context: AppContext, start: str | None = None, end: str | None = None) -> str:
    if not start or not end:
        return "Fehler: Bitte Beginn und Ende des Zeitraums wählen."
    if pd.Timestamp(start) > pd.Timestamp(end):
        return "Fehler: Der Beginn des Zeitraums liegt nach dem Ende."
    try:
        reports = prepare_all(context, start, end)
    except ValueError as error:
        return f"Fehler: {error}"
    if not reports:
        return "Keine Aufbereitung konfiguriert ([preparation] in config/catalog.toml)."
    return "\n".join(
        [
            f"Aufbereitet für {_date(start)} bis {_date(end)}:",
            *(report.summary() for report in reports),
        ]
    )


def _labels(context: AppContext) -> dict[str, str]:
    return {spec.alias: spec.display_label for spec in context.catalog.series}


def raw_coverage(context: AppContext):
    """Heatmap of the current (unprepared) data, as on the Daten tab."""
    _, yearly = coverage_tables(context)
    return coverage_figure(yearly, _labels(context))


def prepared_coverage(context: AppContext):
    """Heatmap of the data kept for preparation, temperatures filled."""
    _, yearly = windowed_coverage(context)
    if yearly.empty:
        return empty_figure("Noch nicht aufbereitet – Zeitraum wählen und „Aufbereiten“ drücken.")
    return coverage_figure(yearly, _labels(context))


MAX_GAP_WINDOWS = 6


def show_gap_detail(context: AppContext, click_data: dict | None, *, prepared: bool):
    """Popup content for a clicked heatmap cell: (visible, title, children).

    Only cells below 100 % open the popup; one chart per gap window of that year shows
    both temperature stations (plus the clicked series if it is not a temperature).
    """
    points = (click_data or {}).get("points") or []
    if not points:
        return False, "", []
    point = points[0]
    labels = {label: alias for alias, label in _labels(context).items()}
    alias = labels.get(point.get("y"))
    z = point.get("z")
    if alias is None or z is None or pd.isna(z) or z >= 100:
        return False, "", []
    year = int(point["x"])
    frame, windows, aliases = gap_detail_frame(context, alias, year, prepared=prepared)
    label = context.catalog.by_alias(alias).display_label
    mode = "aufbereitet" if prepared else "Rohdaten"
    title = f"{label} · {year} ({mode}): {z:.1f} % der Tage"
    if not windows:
        return True, title, [html.Div("Keine Lücken im Datenbereich.", className="hint")]
    views = [
        SeriesView(spec.alias, spec.display_label, spec.info.unit)
        for spec in (context.catalog.by_alias(name) for name in aliases)
    ]
    children = [
        dcc.Graph(
            figure=gap_figure(
                frame, window, views, alias, title=f"{window[0]:%Y-%m-%d} – {window[1]:%Y-%m-%d}"
            )
        )
        for window in windows[:MAX_GAP_WINDOWS]
    ]
    if len(windows) > MAX_GAP_WINDOWS:
        extra = len(windows) - MAX_GAP_WINDOWS
        children.append(html.Div(f"… und {extra} weitere Lückenbereiche.", className="hint"))
    return True, title, children


def window_dates(context: AppContext) -> tuple[str | None, str | None]:
    """Stored window, else the common overlap, as ISO dates for the picker."""
    window = current_window(context)
    return (None, None) if window is None else (_date(window[0]), _date(window[1]))


def update_prep(context: AppContext, alias: str | None):
    """Return (raw heatmap, prepared heatmap, summary, series heatmap, gaps, fits)."""
    raw, prepared = raw_coverage(context), prepared_coverage(context)
    if context.catalog.preparation is None:
        return (
            raw,
            prepared,
            html.Div("Keine Aufbereitung konfiguriert.", className="hint"),
            empty_figure(""),
            "",
            "",
        )
    summary = html_table(summary_rows(context))
    if alias is None:
        return raw, prepared, summary, empty_figure("Keine Reihe ausgewählt."), "", ""
    source = preparation_source(context, alias)
    figure = preparation_figure(source)
    gaps = html_table(gap_rows(context, alias)) if not source.empty else ""
    is_target = alias in context.catalog.preparation.aliases
    fits = html_table(fit_rows(context, alias)) if is_target and not source.empty else ""
    return raw, prepared, summary, figure, gaps, fits


def layout(context: AppContext) -> html.Div:
    config = context.catalog.preparation
    if config is None:
        return html.Div(
            "Keine [preparation]-Konfiguration in config/catalog.toml.", className="page single"
        )
    options = [
        {"label": context.catalog.by_alias(alias).display_label, "value": alias}
        for alias in (spec.alias for spec in context.catalog.series)
    ]
    start, end = window_dates(context)
    return html.Div(
        className="page single",
        children=[
            html.H3("Aktuelle Daten"),
            dcc.Graph(id="prep-raw-coverage"),
            html.H3("Zeitraum"),
            html.Div(
                className="row",
                children=[
                    dcc.DatePickerRange(
                        id="prep-range",
                        start_date=start,
                        end_date=end,
                        display_format="DD.MM.YYYY",
                        start_date_placeholder_text="Von",
                        end_date_placeholder_text="Bis",
                    ),
                    html.Button("Aufbereiten", id="prep-run", className="primary"),
                    html.Span(settings_text(config), className="hint"),
                ],
            ),
            dcc.Loading(html.Pre(id="prep-messages", className="log")),
            html.H3("Aufbereitete Daten"),
            dcc.Graph(id="prep-coverage"),
            html.H3("Übersicht"),
            html.Div(id="prep-summary"),
            html.H3("Verlauf je Tag"),
            dcc.Dropdown(
                id="prep-series",
                options=options,
                value=config.aliases[0],
                clearable=False,
            ),
            dcc.Graph(id="prep-heatmap"),
            html.H3("Lücken der Rohdaten"),
            html.Div(id="prep-gaps"),
            html.H3("Regressionen je Monat"),
            html.Div(id="prep-fits"),
            html.Div(
                id="prep-modal",
                className="modal hidden",
                children=html.Div(
                    className="modal-box",
                    children=[
                        html.Div(
                            className="row",
                            children=[
                                html.H3(id="prep-modal-title", className="grow"),
                                html.Button("Schließen", id="prep-modal-close"),
                            ],
                        ),
                        html.Div(id="prep-modal-body"),
                    ],
                ),
            ),
        ],
    )


def register(app: Dash, context: AppContext) -> None:
    if context.catalog.preparation is None:
        return

    @app.callback(
        Output("prep-messages", "children"),
        Output("prep-raw-coverage", "figure"),
        Output("prep-coverage", "figure"),
        Output("prep-summary", "children"),
        Output("prep-heatmap", "figure"),
        Output("prep-gaps", "children"),
        Output("prep-fits", "children"),
        Input("prep-run", "n_clicks"),
        Input("prep-series", "value"),
        State("prep-range", "start_date"),
        State("prep-range", "end_date"),
    )
    def _update(_clicks, alias, start, end):
        message = run_preparation(context, start, end) if ctx.triggered_id == "prep-run" else ""
        return (message, *update_prep(context, alias))

    @app.callback(
        Output("prep-modal", "className"),
        Output("prep-modal-title", "children"),
        Output("prep-modal-body", "children"),
        Output("prep-raw-coverage", "clickData"),
        Output("prep-coverage", "clickData"),
        Input("prep-raw-coverage", "clickData"),
        Input("prep-coverage", "clickData"),
        Input("prep-modal-close", "n_clicks"),
        prevent_initial_call=True,
    )
    def _gap_popup(raw_click, prepared_click, _close):
        trigger = ctx.triggered_id
        if trigger == "prep-modal-close":
            return "modal hidden", no_update, no_update, None, None
        click = raw_click if trigger == "prep-raw-coverage" else prepared_click
        if not click:  # clickData was just reset
            return no_update, no_update, no_update, no_update, no_update
        visible, title, children = show_gap_detail(
            context, click, prepared=trigger == "prep-coverage"
        )
        if not visible:
            return no_update, no_update, no_update, None, None
        return "modal", title, children, None, None
