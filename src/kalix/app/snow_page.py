"""Interactive snow-model page: parameters, scenario band, discharge comparison, downloads."""

from __future__ import annotations

import json

from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from kalix.app.figures import empty_figure, snow_figure
from kalix.context import AppContext
from kalix.services import SnowRequest, default_snow_period, run_snow_model


def parse_numbers(text: str | None) -> tuple[float, ...]:
    if not text or not text.strip():
        raise ValueError("At least one value is required.")
    try:
        return tuple(float(part) for part in text.replace(";", ",").split(",") if part.strip())
    except ValueError:
        raise ValueError(f"Invalid list of numbers: {text!r}.") from None


def parse_weight_sets(text: str | None) -> tuple[tuple[float, ...], ...]:
    """``"0.75/0.25; 0.5/0.5"`` → ((0.75, 0.25), (0.5, 0.5))."""
    if not text or not text.strip():
        raise ValueError("At least one weight set is required.")
    try:
        return tuple(
            tuple(float(value) for value in group.split("/"))
            for group in text.split(";")
            if group.strip()
        )
    except ValueError:
        raise ValueError(f"Invalid weight sets: {text!r}.") from None


def _number(id_: str, value: float, step: float = 0.1) -> dcc.Input:
    return dcc.Input(id=id_, type="number", value=value, step=step, debounce=True, className="num")


def layout(context: AppContext) -> html.Div:
    snow = context.catalog.snow
    if snow is None:
        return html.Div("No [snow] section in config/catalog.toml.", className="page")
    warmup, display_start, display_end = default_snow_period(context)
    zones = list(snow.zones)
    default_sets = (
        "0.75/0.25; 0.5/0.5; 0.25/0.75"
        if len(zones) == 2
        else "/".join(f"{1 / len(zones):.4g}" for _ in zones)
    )
    zone_inputs = [
        html.Div(
            className="row",
            children=[
                html.Span(
                    context.catalog.by_alias(zone.temperature).display_label, className="grow"
                ),
                dcc.Input(
                    id={"type": "snow-weight", "zone": zone.name},
                    type="number",
                    min=0,
                    max=1,
                    step=0.05,
                    value=zone.weight,
                    debounce=True,
                    className="num",
                ),
            ],
        )
        for zone in zones
    ]
    precipitation = context.catalog.by_alias(snow.precipitation).display_label
    return html.Div(
        className="page",
        children=[
            html.Div(
                className="controls",
                children=[
                    html.Label("Display period"),
                    dcc.DatePickerRange(
                        id="snow-display",
                        start_date=display_start,
                        end_date=display_end,
                        display_format="YYYY-MM-DD",
                    ),
                    html.Label("Warm-up from"),
                    dcc.DatePickerSingle(
                        id="snow-warmup", date=warmup, display_format="YYYY-MM-DD"
                    ),
                    html.Label("Zones (temperature series, weight)"),
                    *zone_inputs,
                    html.Small(f"Precipitation for all zones: {precipitation}", className="hint"),
                    html.Label("Temperatures"),
                    dcc.RadioItems(
                        id="snow-source",
                        options=[
                            {"label": "Prepared (default)", "value": "prepared"},
                            {"label": "Raw data", "value": "raw"},
                        ],
                        value="prepared",
                        inline=True,
                    ),
                    html.Label("Central degree-day factor [mm/(°C·d)]"),
                    dcc.Slider(
                        id="snow-factor",
                        min=0.5,
                        max=8,
                        step=0.5,
                        value=3,
                        marks={value: str(value) for value in (1, 2, 3, 4, 5, 6, 7, 8)},
                    ),
                    html.Label("Thresholds [°C]: snow ≤ / rain ≥ / melt >"),
                    html.Div(
                        className="row",
                        children=[
                            _number("snow-t-snow", -1.0),
                            _number("snow-t-rain", 1.0),
                            _number("snow-t-melt", 0.0),
                        ],
                    ),
                    html.Label("Scenarios: degree-day factors"),
                    dcc.Input(id="snow-scenario-factors", value="2, 3, 5", debounce=True),
                    html.Label("Scenarios: weight sets (zone order)"),
                    dcc.Input(id="snow-scenario-weights", value=default_sets, debounce=True),
                    html.Div(
                        className="row",
                        children=[
                            html.Button("Download CSV", id="snow-download-csv"),
                            html.Button("Metadata (JSON)", id="snow-download-json"),
                        ],
                    ),
                    dcc.Download(id="snow-download"),
                    dcc.Store(id="snow-result"),
                ],
            ),
            html.Div(
                className="output",
                children=[
                    dcc.Loading(dcc.Graph(id="snow-graph", figure=empty_figure("Loading…"))),
                    html.Div(id="snow-messages"),
                    html.P(
                        "Uncalibrated snow-store proxy: weights are assumptions, not "
                        "measured area fractions. The range is not a confidence interval.",
                        className="hint",
                    ),
                ],
            ),
        ],
    )


def update_snow(
    context: AppContext,
    display_start,
    display_end,
    warmup,
    weights: list[float | None],
    factor,
    t_snow,
    t_rain,
    t_melt,
    scenario_factors: str,
    scenario_weights: str,
    source: str = "prepared",
):
    """Return (figure, messages, stored result) for the current inputs."""
    snow = context.catalog.snow
    try:
        request = SnowRequest(
            warmup_start=warmup,
            display_start=display_start,
            display_end=display_end,
            zone_weights={
                zone.name: float(weight or 0.0)
                for zone, weight in zip(snow.zones, weights, strict=True)
            },
            central_factor=float(factor),
            scenario_factors=parse_numbers(scenario_factors),
            scenario_weight_sets=parse_weight_sets(scenario_weights),
            snow_temperature_c=float(t_snow),
            rain_temperature_c=float(t_rain),
            melt_temperature_c=float(t_melt),
            use_prepared=source != "raw",
        )
    except (TypeError, ValueError) as error:
        return empty_figure("Invalid input."), _messages([str(error)], error=True), None
    outcome = run_snow_model(context, request)
    if outcome.error:
        return (
            empty_figure("No calculation possible."),
            _messages([outcome.error], error=True),
            None,
        )
    discharge_label = (
        context.catalog.by_alias(snow.discharge).display_label if snow.discharge else "Discharge"
    )
    figure = snow_figure(
        outcome.result.frame,
        outcome.zone_labels,
        discharge_column=snow.discharge,
        discharge_label=discharge_label,
    )
    convergence = ", ".join(
        f"Factor {factor_}: {info['first_convergence_date'] or 'not converged'}"
        for factor_, info in outcome.result.convergence.items()
    )
    notices = [*outcome.notices, f"Convergence of initial states (0 vs. 1000 mm): {convergence}."]
    stored = {
        "csv": outcome.result.frame.to_csv(index_label="date", lineterminator="\n"),
        "metadata": outcome.result.metadata,
    }
    return figure, _messages(notices), stored


def _messages(lines: list[str], error: bool = False) -> html.Ul:
    return html.Ul([html.Li(line) for line in lines], className="error" if error else "notice")


def register(app: Dash, context: AppContext) -> None:
    if context.catalog.snow is None:
        return

    @app.callback(
        Output("snow-graph", "figure"),
        Output("snow-messages", "children"),
        Output("snow-result", "data"),
        Input("snow-display", "start_date"),
        Input("snow-display", "end_date"),
        Input("snow-warmup", "date"),
        Input({"type": "snow-weight", "zone": ALL}, "value"),
        Input("snow-factor", "value"),
        Input("snow-t-snow", "value"),
        Input("snow-t-rain", "value"),
        Input("snow-t-melt", "value"),
        Input("snow-scenario-factors", "value"),
        Input("snow-scenario-weights", "value"),
        Input("snow-source", "value"),
    )
    def _update(*args):
        return update_snow(context, *args)

    @app.callback(
        Output("snow-download", "data"),
        Input("snow-download-csv", "n_clicks"),
        Input("snow-download-json", "n_clicks"),
        State("snow-result", "data"),
        prevent_initial_call=True,
    )
    def _download(csv_clicks, json_clicks, stored):
        if not stored:
            return no_update
        if ctx.triggered_id == "snow-download-csv":
            return dcc.send_string(stored["csv"], "snow_model.csv")
        text = json.dumps(stored["metadata"], indent=2, ensure_ascii=False, default=str)
        return dcc.send_string(text, "snow_model.json")
