"""Data-preparation tab: how each temperature day was obtained, gaps, and the regression fits."""

from __future__ import annotations

import pandas as pd
from dash import Dash, Input, Output, ctx, dcc, html

from kalix.analysis.preparation import MONTH_NAMES
from kalix.app.data_page import html_table
from kalix.app.figures import empty_figure, preparation_figure
from kalix.context import AppContext
from kalix.core.config import PreparationConfig
from kalix.services import preparation_gaps, preparation_source, prepare_all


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


def run_preparation(context: AppContext) -> str:
    try:
        reports = prepare_all(context)
    except ValueError as error:
        return f"Fehler: {error}"
    if not reports:
        return "Keine Aufbereitung konfiguriert ([preparation] in config/catalog.toml)."
    return "\n".join(["Aufbereitet:", *(report.summary() for report in reports)])


def update_prep(context: AppContext, alias: str | None):
    """Return (summary, heatmap, gaps, fits) for the selected series."""
    if context.catalog.preparation is None:
        return (
            html.Div("Keine Aufbereitung konfiguriert.", className="hint"),
            empty_figure(""),
            "",
            "",
        )
    summary = html_table(summary_rows(context))
    if alias is None:
        return summary, empty_figure("Keine Reihe ausgewählt."), "", ""
    spec = context.catalog.by_alias(alias)
    source = preparation_source(context, alias)
    figure = preparation_figure(source, title=spec.display_label)
    gaps = html_table(gap_rows(context, alias)) if not source.empty else ""
    fits = html_table(fit_rows(context, alias)) if not source.empty else ""
    return summary, figure, gaps, fits


def layout(context: AppContext) -> html.Div:
    config = context.catalog.preparation
    if config is None:
        return html.Div(
            "Keine [preparation]-Konfiguration in config/catalog.toml.", className="page single"
        )
    options = [
        {"label": context.catalog.by_alias(alias).display_label, "value": alias}
        for alias in config.aliases
    ]
    return html.Div(
        className="page single",
        children=[
            html.Div(
                className="row",
                children=[
                    html.Button("Neu aufbereiten", id="prep-run", className="primary"),
                    html.Span(settings_text(config), className="hint"),
                ],
            ),
            dcc.Loading(html.Pre(id="prep-messages", className="log")),
            html.H3("Übersicht"),
            html.Div(id="prep-summary"),
            html.H3("Verlauf je Tag"),
            dcc.Dropdown(
                id="prep-series",
                options=options,
                value=options[0]["value"],
                clearable=False,
            ),
            dcc.Graph(id="prep-heatmap"),
            html.H3("Lücken der Rohdaten"),
            html.Div(id="prep-gaps"),
            html.H3("Regressionen je Monat"),
            html.Div(id="prep-fits"),
        ],
    )


def register(app: Dash, context: AppContext) -> None:
    if context.catalog.preparation is None:
        return

    @app.callback(
        Output("prep-messages", "children"),
        Output("prep-summary", "children"),
        Output("prep-heatmap", "figure"),
        Output("prep-gaps", "children"),
        Output("prep-fits", "children"),
        Input("prep-run", "n_clicks"),
        Input("prep-series", "value"),
    )
    def _update(_clicks, alias):
        message = run_preparation(context) if ctx.triggered_id == "prep-run" else ""
        return (message, *update_prep(context, alias))
