from __future__ import annotations

import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

from src.forecast import category_scores, score_breakdown
from src.market_session import ReportNotReady, completed_report_session
from src.pipeline import run_daily_update_with_indicators


def _pct(value: float | None) -> str:
    return "Unavailable" if value is None else f"{value:.2%}"


def _number(value: float | None, digits: int = 2) -> str:
    return "Unavailable" if value is None else f"{value:,.{digits}f}"


def _trend_assessment(latest: pd.Series) -> tuple[str, str]:
    values = {}
    for key in ("spy_close", "sma_20", "sma_50", "sma_200"):
        value = latest.get(key)
        values[key] = None if value is None or pd.isna(value) else float(value)

    close = values["spy_close"]
    sma_20 = values["sma_20"]
    sma_50 = values["sma_50"]
    sma_200 = values["sma_200"]
    if close is None or sma_50 is None or sma_200 is None:
        direction = "Direction unavailable"
        direction_detail = "Requires SPY close, SMA50, and SMA200"
    elif close > sma_50 and sma_50 > sma_200:
        direction = "Bullish"
        direction_detail = f"Close ${close:,.2f} > SMA50 ${sma_50:,.2f} > SMA200 ${sma_200:,.2f}"
    elif close < sma_50 and sma_50 < sma_200:
        direction = "Bearish"
        direction_detail = f"Close ${close:,.2f} < SMA50 ${sma_50:,.2f} < SMA200 ${sma_200:,.2f}"
    else:
        direction = "Mixed"
        direction_detail = f"Close ${close:,.2f}; SMA50 ${sma_50:,.2f}; SMA200 ${sma_200:,.2f}"

    if close is None or sma_20 is None or sma_50 is None:
        strength = "Strength unavailable"
        strength_detail = "Requires SPY close, SMA20, and SMA50"
    elif close > sma_20 and sma_20 > sma_50:
        strength = "strengthening"
        strength_detail = f"Close ${close:,.2f} > SMA20 ${sma_20:,.2f} > SMA50 ${sma_50:,.2f}"
    elif close < sma_20 and sma_20 < sma_50:
        strength = "weakening"
        strength_detail = f"Close ${close:,.2f} < SMA20 ${sma_20:,.2f} < SMA50 ${sma_50:,.2f}"
    else:
        strength = "mixed momentum"
        strength_detail = f"Close ${close:,.2f}; SMA20 ${sma_20:,.2f}; SMA50 ${sma_50:,.2f}"

    rules = "Direction: close > SMA50 > SMA200 is bullish; close < SMA50 < SMA200 is bearish. Strength: close > SMA20 > SMA50 is strengthening; close < SMA20 < SMA50 is weakening. Other comparisons are mixed."
    return f"{direction} · {strength}", f"Direction: {direction_detail}. Momentum: {strength_detail}. {rules}"


def _indicator_value(latest: pd.Series, key: str) -> float | None:
    value = latest.get(key)
    return None if value is None or pd.isna(value) else float(value)


def _breadth_summary(latest: pd.Series) -> str:
    relative_return = _indicator_value(latest, "rsp_spy_return_20d")
    if relative_return is None:
        summary = "Equal-weight versus cap-weight participation proxy unavailable."
        detail = "20-session RSP/SPY relative return unavailable. True constituent-level market breadth is unavailable."
    elif relative_return > 0:
        summary = "Proxy suggests broader participation: equal-weight RSP outperformed cap-weighted SPY."
        detail = f"20-session RSP/SPY relative return: {relative_return:.2%}. This is consistent with broader participation within the S&P 500, but is not a constituent-level breadth measure."
    elif relative_return < 0:
        summary = "Proxy suggests narrower, cap-weighted leadership: equal-weight RSP underperformed SPY."
        detail = f"20-session RSP/SPY relative return: {relative_return:.2%}. This is consistent with narrower participation within the S&P 500, but is not a constituent-level breadth measure."
    else:
        summary = "Equal-weight RSP and cap-weighted SPY were in line over 20 sessions."
        detail = "20-session RSP/SPY relative return: 0.00%. True constituent-level market breadth is unavailable."
    detail += " The report does not include the percentage of constituents above moving averages or advance/decline statistics."
    return _card("Market participation proxy", summary, detail)


def _market_conditions_cards(latest: pd.Series) -> str:
    credit_ratio = _indicator_value(latest, "credit_ratio")
    credit_change = _indicator_value(latest, "credit_return_20d")
    if credit_change is None:
        credit_summary = "20-session LQD/IEF relative-price change unavailable; no credit-proxy interpretation."
    elif credit_change > 0:
        credit_summary = "LQD outperformed IEF over 20 sessions, a relative-price proxy for easing credit conditions."
    elif credit_change < 0:
        credit_summary = "LQD underperformed IEF over 20 sessions, a relative-price proxy for tighter credit conditions."
    else:
        credit_summary = "LQD/IEF was unchanged over 20 sessions; the credit proxy is neutral over this window."
    credit_detail = f"LQD/IEF ratio: {_number(credit_ratio, 4)}. 20-session change: {_pct(credit_change)}. This is a bond relative-price proxy, not a directly observed credit spread."

    vix = _indicator_value(latest, "vix")
    vix_change = _indicator_value(latest, "vix_change_5d")
    vix_percentile = _indicator_value(latest, "vix_percentile_5y")
    if vix is None:
        volatility_summary = "Spot VIX unavailable; volatility interpretation unavailable."
    elif vix_change is None:
        volatility_summary = f"Spot VIX is {vix:.2f}; its 5-session change is unavailable."
    elif vix_change > 0:
        volatility_summary = f"Spot VIX is {vix:.2f} and rising over 5 sessions, indicating increased implied-volatility stress."
    elif vix_change < 0:
        volatility_summary = f"Spot VIX is {vix:.2f} and falling over 5 sessions, indicating easing implied-volatility stress."
    else:
        volatility_summary = f"Spot VIX is {vix:.2f} and unchanged over 5 sessions."
    volatility_detail = f"Spot VIX: {_number(vix)}. 5-session change: {_pct(vix_change)}. 5-year historical percentile: {_pct(vix_percentile)}. Spot VIX is not a futures term structure."

    curve = _indicator_value(latest, "curve_10y_3m_pct")
    curve_change = _indicator_value(latest, "curve_10y_3m_change_20d")
    ten_year = _indicator_value(latest, "treasury_10y_pct")
    three_month = _indicator_value(latest, "treasury_3m_pct")
    if curve is None:
        treasury_summary = "10y–3m curve unavailable; Treasury curve interpretation unavailable."
    elif curve < 0:
        treasury_summary = f"The 10y–3m curve is inverted at {curve:.2f} percentage points."
    elif curve > 0:
        treasury_summary = f"The 10y–3m curve has a positive slope at {curve:.2f} percentage points."
    else:
        treasury_summary = "The 10y–3m curve is flat."
    if curve_change is None:
        curve_movement = "20-session curve change unavailable."
    elif curve_change > 0:
        curve_movement = f"The curve widened by {curve_change:.2f} percentage points over 20 sessions."
    elif curve_change < 0:
        curve_movement = f"The curve narrowed by {abs(curve_change):.2f} percentage points over 20 sessions."
    else:
        curve_movement = "The curve was unchanged over 20 sessions."
    treasury_detail = f"10-year yield: {_number(ten_year)}%. 3-month yield: {_number(three_month)}%. 10y–3m spread: {_number(curve)} percentage points. {curve_movement}"

    cards = [
        _card("Credit conditions proxy", credit_summary, credit_detail),
        _card("Volatility conditions", volatility_summary, volatility_detail),
        _card("Treasury curve", treasury_summary, treasury_detail),
    ]
    return '<div class="grid">' + "".join(cards) + "</div>"


def _daily_snapshot(report_date: str, latest: pd.Series, forecast_result: dict) -> dict:
    def value(result: dict, key: str) -> float | None:
        item = result.get(key)
        return None if item is None or pd.isna(item) else float(item)

    return {
        "date": report_date,
        "spy_close": value(latest, "spy_close"),
        "regime": forecast_result.get("regime"),
        "decision": forecast_result.get("decision"),
        "score": value(forecast_result, "score"),
        "positive_probability": value(forecast_result, "positive_probability"),
        "median_return": value(forecast_result, "median_return"),
        "p10_return": value(forecast_result, "p10_return"),
        "p90_return": value(forecast_result, "p90_return"),
        "decline_5pct_probability": value(forecast_result, "decline_5pct_probability"),
        "breadth_proxy_return_20d": value(latest, "rsp_spy_return_20d"),
        "credit_return_20d": value(latest, "credit_return_20d"),
        "vix": value(latest, "vix"),
        "curve_10y_3m_pct": value(latest, "curve_10y_3m_pct"),
    }


def _history_cell(value: float | None, formatter) -> str:
    return "Unavailable" if value is None else formatter(value)


def _history_table(history: list[dict]) -> str:
    rows = []
    for item in sorted(history, key=lambda row: row["date"], reverse=True)[:7]:
        values = [
            html.escape(item["date"]),
            _history_cell(item.get("spy_close"), lambda number: f"${number:,.2f}"),
            html.escape(item.get("regime") or "Unavailable"),
            html.escape(item.get("decision") or "Unavailable"),
            _history_cell(item.get("score"), lambda number: f"{number:.1f}/100"),
            _history_cell(item.get("positive_probability"), lambda number: f"{number:.2%}"),
            _history_cell(item.get("median_return"), lambda number: f"{number:.2%}"),
            f"{_history_cell(item.get('p10_return'), lambda number: f'{number:.2%}')} to {_history_cell(item.get('p90_return'), lambda number: f'{number:.2%}')}",
            _history_cell(item.get("decline_5pct_probability"), lambda number: f"{number:.2%}"),
        ]
        rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>")
    headings = ("Session", "SPY close", "Regime", "Decision", "Score", "Positive return", "Median return", "10th–90th percentile", "Decline ≥5%")
    header = "".join(f"<th>{html.escape(title)}</th>" for title in headings)
    return '<div class="table-wrap"><table><thead><tr>' + header + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"


def _changes_section(report_date: str, history: list[dict], session_index: pd.Index) -> str:
    current = next((item for item in history if item.get("date") == report_date), None)
    if current is None:
        return "<p>No current-session snapshot is available for comparison.</p>"
    previous = max(
        (item for item in history if item.get("date", "") < report_date),
        key=lambda item: item.get("date", ""),
        default=None,
    )
    if previous is None:
        return "<p>No earlier report snapshot is available yet.</p>"

    prior_sessions = pd.DatetimeIndex(session_index).normalize()
    current_session = pd.Timestamp(report_date).normalize()
    previous_sessions = prior_sessions[prior_sessions < current_session]
    if len(previous_sessions) == 0:
        return "<p>Market-session history is unavailable; no comparison was made.</p>"
    prior_market_session = previous_sessions[-1].strftime("%Y-%m-%d")
    if previous["date"] not in set(prior_sessions.strftime("%Y-%m-%d")):
        return f'<p>Previous report snapshot ({html.escape(previous["date"])}) is outside the available market-session history; comparison omitted as stale.</p>'
    elapsed_sessions = int(((prior_sessions > pd.Timestamp(previous["date"]).normalize()) & (prior_sessions <= current_session)).sum())
    if elapsed_sessions > 5:
        return f'<p>Previous report snapshot: {html.escape(previous["date"])}. It is {elapsed_sessions} market sessions old; comparison omitted as stale.</p>'
    if previous["date"] == prior_market_session:
        context = f'Compared with previous market session ({html.escape(previous["date"])}).'
    else:
        context = f'Compared with previous available report ({html.escape(previous["date"])}); {elapsed_sessions} market sessions elapsed, so this is not a previous-session comparison.'

    rows = []
    categorical = (("Market regime", "regime"), ("Decision", "decision"))
    for label, key in categorical:
        before = previous.get(key)
        after = current.get(key)
        if before is None or after is None:
            rows.append((label, before or "Unavailable", after or "Unavailable", "Unavailable in one or both snapshots"))
        elif before != after:
            rows.append((label, str(before), str(after), "Changed"))

    def numeric_change(label: str, key: str, formatter, delta_formatter, threshold: float) -> None:
        before = previous.get(key)
        after = current.get(key)
        if before is None or after is None:
            rows.append((label, formatter(before) if before is not None else "Unavailable", formatter(after) if after is not None else "Unavailable", "Unavailable in one or both snapshots"))
            return
        delta = float(after) - float(before)
        if abs(delta) >= threshold:
            rows.append((label, formatter(float(before)), formatter(float(after)), delta_formatter(delta)))

    numeric_change("Composite score", "score", lambda value: f"{value:.1f}", lambda delta: f"{delta:+.1f} points", 1.0)
    numeric_change(
        "SPY close", "spy_close", lambda value: f"${value:,.2f}",
        lambda delta: f"{delta / float(previous['spy_close']):+.2%}",
        abs(float(previous.get("spy_close") or 0)) * 0.005 if previous.get("spy_close") is not None else float("inf"),
    )
    for label, key in (("Breadth proxy (20-session RSP/SPY return)", "breadth_proxy_return_20d"), ("Credit proxy (20-session LQD/IEF return)", "credit_return_20d")):
        numeric_change(label, key, lambda value: f"{value:.2%}", lambda delta: f"{delta * 100:+.2f} percentage points", 0.005)
    numeric_change("Spot VIX", "vix", lambda value: f"{value:.2f}", lambda delta: f"{delta:+.2f} points", 1.0)
    numeric_change("10y–3m curve", "curve_10y_3m_pct", lambda value: f"{value:.2f} percentage points", lambda delta: f"{delta:+.2f} percentage points", 0.10)
    if not rows:
        return f"<p>{context} No defined meaningful-change thresholds were crossed. Thresholds: score ≥1 point; SPY close ≥0.5%; breadth and credit proxies ≥0.50 percentage points; spot VIX ≥1 point; Treasury curve ≥0.10 percentage points. Regime and decision changes are always shown.</p>"

    table_rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<p>{context}</p><div class=\"table-wrap\"><table><thead><tr><th>Measure</th><th>Before</th><th>After</th><th>Change</th></tr></thead><tbody>{table_rows}</tbody></table></div><p class=\"chart-caption\">Thresholds: score ≥1 point; SPY close ≥0.5%; breadth and credit proxies ≥0.50 percentage points; spot VIX ≥1 point; Treasury curve ≥0.10 percentage points. Regime and decision changes are always shown.</p>"


def _outlook_conditions(forecast_result: dict) -> str:
    rules = (
        "<ul><li>BUY BIAS at a composite score of +35 or higher.</li>"
        "<li>HOLD between −35 and +35.</li>"
        "<li>REDUCE RISK at −35 or lower.</li></ul>"
        "<p>Market-regime labels use separate boundaries: bullish at +20 or higher, bearish at −20 or lower, and neutral between them.</p>"
    )
    score = forecast_result.get("score")
    if forecast_result.get("status") != "available" or score is None or pd.isna(score):
        return rules + "<p>Current score or evidence is insufficient; distance to a decision threshold cannot be calculated.</p><p>There are no independent indicator triggers. Only the weighted composite score changes the decision label; other indicator thresholds are unspecified unless shown in the scoring rules.</p>"

    score = float(score)
    if score >= 35:
        position = f"Current score: {score:.1f} (BUY BIAS). It must fall below +35 to leave BUY BIAS; a score of −35 or lower gives REDUCE RISK."
    elif score <= -35:
        position = f"Current score: {score:.1f} (REDUCE RISK). It must rise above −35 to leave REDUCE RISK; a score of +35 or higher gives BUY BIAS."
    else:
        position = f"Current score: {score:.1f} (HOLD). It needs to rise {35 - score:.1f} points to reach BUY BIAS at +35, or fall {score + 35:.1f} points to reach REDUCE RISK at −35."

    contributors = sorted(
        (
            item for item in forecast_result.get("score_breakdown", [])
            if item.get("Category score") is not None and item.get("Composite contribution") is not None
        ),
        key=lambda item: abs(item["Composite contribution"]),
        reverse=True,
    )[:3]
    if contributors:
        rows = []
        for item in contributors:
            rows.append(
                "<tr><td>"
                + html.escape(item["Category"])
                + "</td><td>"
                + html.escape(item["Input"])
                + f"</td><td>{item['Category score']:+.1f}</td><td>{item['Composite contribution']:+.2f}</td><td>"
                + html.escape(item["Scoring rule"])
                + "</td></tr>"
            )
        drivers = '<h3>Largest current score contributions</h3><p>These inputs move the composite through their displayed weighted contributions; they are not independent triggers.</p><div class="table-wrap"><table><thead><tr><th>Category</th><th>Current input</th><th>Score</th><th>Contribution</th><th>Scoring rule</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
    else:
        drivers = "<p>Current contributing inputs are unavailable.</p>"
    return rules + f"<p>{html.escape(position)}</p>" + drivers + "<p>Only the composite score changes the decision label. No separate action thresholds are defined for individual indicators beyond their documented scoring formulas.</p>"


def _card(title: str, value: str, detail: str) -> str:
    return (
        '<section class="card"><div class="label">'
        + html.escape(title)
        + '</div><div class="value">'
        + html.escape(value)
        + '</div><div class="detail">'
        + html.escape(detail)
        + "</div></section>"
    )


def _score_charts(score_history: pd.DataFrame) -> str:
    score_columns = {
        "Price and momentum": "return_20d",
        "Breadth proxy": "rsp_spy_return_20d",
        "Credit conditions": "credit_return_20d",
        "Volatility": "vix",
        "Treasury curve": "curve_10y_3m_pct",
    }
    categories = list(category_scores(score_history.iloc[-1]))
    charts = []
    for index, category in enumerate(categories):
        input_column = score_columns.get(category)
        if input_column and input_column in score_history:
            history = score_history.dropna(subset=[input_column])
        elif input_column:
            history = score_history.iloc[0:0]
        else:
            history = score_history
        scored_history = [category_scores(row) for _, row in history.iterrows()]
        daily_scores = pd.Series(
            pd.to_numeric([scores[category] for scores in scored_history], errors="coerce"),
            index=history.index,
            name=category,
        )
        candles = daily_scores.resample("W-FRI").ohlc().dropna()
        if candles.empty:
            charts.append(
                '<figure class="score-chart-card"><figcaption>'
                + html.escape(category)
                + '</figcaption><p class="chart-caption">No valid score history is available for this category.</p></figure>'
            )
            continue
        figure = go.Figure(
            go.Candlestick(
                x=candles.index,
                open=candles["open"],
                high=candles["high"],
                low=candles["low"],
                close=candles["close"],
                name=category,
                increasing_line_color="#16a34a",
                decreasing_line_color="#d97706",
                whiskerwidth=0.6,
                hovertemplate="Week: %{x|%b %d, %Y}<br>Open: %{open:.1f}<br>High: %{high:.1f}<br>Low: %{low:.1f}<br>Close: %{close:.1f}<extra></extra>",
            )
        )
        figure.add_hline(y=0, line_color="#94a3b8", line_dash="dot", line_width=1)
        figure.update_layout(
            height=440,
            margin={"l": 55, "r": 24, "t": 16, "b": 24},
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            hovermode="x unified",
            dragmode="pan",
            showlegend=False,
            font={"family": "Inter, system-ui, sans-serif", "color": "#526174", "size": 12},
            xaxis={
                "showgrid": False,
                "range": [
                    (candles.index[-1] - pd.DateOffset(years=5)).strftime("%Y-%m-%d"),
                    candles.index[-1].strftime("%Y-%m-%d"),
                ],
                "rangeslider": {"visible": True, "thickness": 0.12},
                "rangeselector": {
                    "buttons": [
                        {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                        {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                        {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                        {"count": 5, "label": "5Y", "step": "year", "stepmode": "backward"},
                        {"step": "all", "label": "All"},
                    ],
                    "font": {"size": 11},
                },
            },
            yaxis={
                "autorange": True,
                "title": "Score",
                "gridcolor": "#e2e8f0",
                "zeroline": False,
                "fixedrange": False,
            },
        )
        chart_html = to_html(
            figure,
            full_html=False,
            include_plotlyjs="cdn" if index == 0 else False,
            config={"responsive": True, "scrollZoom": True, "displaylogo": False},
            div_id=f"score-chart-{index}",
        )
        charts.append(
            '<figure class="score-chart-card"><figcaption>'
            + html.escape(category)
            + f'<strong>{candles["close"].iloc[-1]:+.1f}</strong></figcaption>'
            + chart_html
            + "</figure>"
        )
    return '<div class="score-chart-grid">' + "".join(charts) + "</div>"


def render_daily_report(report_date: str, forecast_result: dict, latest: pd.Series, source: str, score_history: pd.DataFrame, recent_history: list[dict] | None = None) -> str:
    available = forecast_result.get("status") == "available"
    score = forecast_result.get("score") if available else None
    score_label = _number(score, 1) + "/100" if score is not None else "Insufficient evidence"
    decision = forecast_result.get("decision", "Insufficient evidence")
    regime = forecast_result.get("regime", "Insufficient evidence")
    trend_label, trend_detail = _trend_assessment(latest)
    comparison_history = recent_history or [_daily_snapshot(report_date, latest, forecast_result)]
    cards = [
        _card("SPY adjusted close", f"${latest['spy_close']:,.2f}", f"Session ending {report_date}"),
        _card("Trend direction and strength", trend_label, trend_detail),
        _card("Market regime", regime, forecast_result.get("regime_reason", "Not available")),
        _card("Heuristic decision", decision, forecast_result.get("decision_reason", "Not available")),
        _card("Composite score", score_label, "Weighted heuristic score, not a probability"),
    ]
    if available:
        cards.extend(
            [
                _card("Positive-return frequency", _pct(forecast_result["positive_probability"]), "Historical 20-session analogues"),
                _card("Median forward return", _pct(forecast_result["median_return"]), "Historical 20-session outcomes"),
                _card(
                    "10th–90th percentile",
                    f"{_pct(forecast_result['p10_return'])} to {_pct(forecast_result['p90_return'])}",
                    "Historical return range, not a calibrated interval",
                ),
                _card("Decline ≥5% frequency", _pct(forecast_result["decline_5pct_probability"]), "Intraperiod decline from forecast-day close"),
            ]
        )
    card_markup = "\n".join(cards)
    if available:
        score_rows = []
        score_charts = _score_charts(score_history)
        for item in forecast_result["score_breakdown"]:
            category_score = "Unavailable" if item["Category score"] is None else f"{item['Category score']:+.1f}"
            score_rows.append(
                "<tr><td>"
                + html.escape(item["Category"])
                + "</td><td>"
                + html.escape(item["Input"])
                + f"</td><td>{category_score}</td><td>{item['Weight']:.0%}</td><td>{item['Composite contribution']:+.2f}</td><td>"
                + html.escape(item["Scoring rule"])
                + "</td></tr>"
            )
        score_table = (
            "<h2>Decision breakdown</h2><p>"
            + html.escape(forecast_result["decision_reason"])
            + "</p><p>"
            + html.escape(forecast_result["decision_inputs"])
            + '</p><p>Sector rotation is not implemented and is excluded from the composite score; its effective weight is 0% until validated sector data and a scoring method are added.</p><h3>Category score history</h3><p class="chart-caption">Each chart shows weekly OHLC candles of available daily category scores, on a −100 to +100 scale; the default view is the latest five years.</p>'
            + score_charts
            + '<div class="table-wrap"><table><thead><tr><th>Category</th><th>Current input</th><th>Score</th><th>Weight</th><th>Contribution</th><th>Scoring rule</th></tr></thead><tbody>'
            + "".join(score_rows)
            + "</tbody></table></div>"
        )
        historical_detail = (
            f"<p>The historical reference uses {forecast_result['observations']:,} matured observations selected by the sign of the current trailing 20-session SPY return. Forward 20-session windows overlap, so observations are not independent. These frequencies are descriptive historical rates, not calibrated probabilities or guarantees.</p>"
        )
    else:
        score_table = "<h2>Decision breakdown</h2><p>Insufficient historical evidence to produce a score or decision.</p><p>Sector rotation is not implemented and is excluded from the composite score; its effective weight is 0% until validated sector data and a scoring method are added.</p>"
        historical_detail = "<p>Insufficient matured history for a historical 20-session reference.</p>"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Daily SPY market intelligence report for {html.escape(report_date)}">
<title>SPY Daily Report — {html.escape(report_date)}</title>
<style>
:root {{ color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #182230; background: #f5f7fb; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; }}
main {{ width: min(1120px, calc(100% - 36px)); margin: 44px auto 80px; }}
header {{ margin-bottom: 28px; }}
a {{ color: #1d4ed8; }}
.eyebrow {{ color: #64748b; font-size: .82rem; letter-spacing: .08em; text-transform: uppercase; }}
h1 {{ margin: 8px 0; font-size: clamp(2rem, 5vw, 3.2rem); letter-spacing: -.04em; }}
.subtitle {{ color: #526174; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 24px 0 38px; }}
.card {{ border: 1px solid #e2e8f0; border-radius: 14px; background: white; padding: 20px; min-height: 132px; }}
.label {{ color: #64748b; font-size: .88rem; }}
.value {{ margin: 12px 0; font-size: 1.75rem; font-weight: 700; letter-spacing: -.03em; }}
.detail {{ color: #64748b; font-size: .86rem; line-height: 1.5; }}
section.content {{ border-top: 1px solid #dbe2ea; padding-top: 18px; margin-top: 30px; }}
h2 {{ margin-top: 0; }}
.table-wrap {{ overflow-x: auto; }}
.score-chart-grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; margin: 12px 0 24px; }}
.score-chart-card {{ min-width: 0; margin: 0; padding: 20px; border: 1px solid #e2e8f0; border-radius: 12px; background: white; }}
.score-chart-card figcaption {{ display: flex; justify-content: space-between; gap: 12px; font-size: .92rem; font-weight: 600; }}
.score-chart-card figcaption strong {{ font-variant-numeric: tabular-nums; }}
.score-chart-card svg {{ display: block; width: 100%; height: auto; margin-top: 12px; }}
.chart-caption {{ color: #64748b; font-size: .9rem; margin-bottom: 0; }}
table {{ border-collapse: collapse; width: 100%; background: white; font-size: .9rem; }}
th, td {{ padding: 11px 12px; border: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
th {{ background: #eef2f7; white-space: nowrap; }}
.notice {{ background: #fff8e6; border: 1px solid #f3d58a; border-radius: 12px; padding: 16px 18px; color: #684c0d; line-height: 1.55; }}
footer {{ color: #64748b; margin-top: 40px; font-size: .86rem; line-height: 1.6; }}
@media (max-width: 600px) {{ main {{ width: min(100% - 24px, 1120px); margin-top: 24px; }} .card {{ min-height: 0; }} }}
</style>
</head>
<body>
<main>
<header><a href="../index.html">← All daily reports</a><div class="eyebrow">SPY Market Intelligence · Daily report</div><h1>{html.escape(report_date)}</h1><p class="subtitle">Latest market session · Source: {html.escape(source)}</p></header>
<div class="grid">{card_markup}</div>
<section class="content"><h2>What would change the outlook</h2>{_outlook_conditions(forecast_result)}</section>
<section class="content"><h2>Last 7 sessions</h2><p class="chart-caption">Daily values as published for each session. Historical return frequencies and ranges are descriptive, not calibrated probabilities.</p>{_history_table(comparison_history)}</section>
<section class="content"><h2>Changes since the previous report</h2>{_changes_section(report_date, comparison_history, score_history.index)}</section>
<section class="content"><h2>Market breadth and rally participation</h2><p class="chart-caption">RSP/SPY compares an equal-weight S&P 500 ETF with cap-weighted SPY; it is a relative-strength proxy, not comprehensive market breadth.</p><div class="grid">{_breadth_summary(latest)}</div></section>
<section class="content"><h2>Credit, volatility and Treasury conditions</h2><p class="chart-caption">Summaries are rule-based interpretations of the displayed readings. LQD/IEF is a relative-price proxy, not a credit spread. VIX is spot volatility, not a futures term structure.</p>{_market_conditions_cards(latest)}</section>
<section class="content"><h2>Historical 20-session reference</h2>{historical_detail}</section>
<section class="content">{score_table}</section>
<section class="content"><h2>Data and model limitations</h2><div class="notice">For educational and informational purposes only; not investment advice or a recommendation to buy or sell securities. Market data can be delayed, revised, incomplete, or inaccurate. Scores and forecasts are heuristic and unvalidated. Historical results do not guarantee future performance. The historical observations overlap and should not be interpreted as statistically independent.</div></section>
<footer><p>Data: Yahoo Finance through yfinance; best-effort and not a licensed production feed. Verify provider terms before redistribution.</p><p>Published automatically by the SPY Market Intelligence GitHub Actions workflow.</p></footer>
</main>
</body>
</html>
"""


def render_index(report_files: list[Path]) -> str:
    dates = sorted((path.stem for path in report_files), reverse=True)
    if dates:
        latest = dates[0]
        links = "".join(
            f'<li><a href="reports/{html.escape(date)}.html">{html.escape(date)}</a>'
            + (" <strong>Latest</strong>" if date == latest else "")
            + "</li>"
            for date in dates
        )
        summary = f'<p>Latest report: <a href="reports/{html.escape(latest)}.html">{html.escape(latest)}</a></p>'
    else:
        links = "<li>No daily reports have been published yet.</li>"
        summary = "<p>The first report will appear after the next successful scheduled run.</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="Daily SPY market intelligence reports"><title>SPY Market Intelligence Reports</title>
<style>:root {{ font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #182230; background: #f5f7fb; }} body {{ margin: 0; }} main {{ width: min(840px, calc(100% - 36px)); margin: 64px auto; }} h1 {{ letter-spacing: -.04em; }} .panel {{ background: white; border: 1px solid #e2e8f0; border-radius: 14px; padding: 24px; }} a {{ color: #1d4ed8; }} li {{ padding: 8px 0; }} .note {{ color: #64748b; line-height: 1.6; }}</style></head>
<body><main><p class="note">SPY Market Intelligence · Automated daily archive</p><h1>Daily market reports</h1><section class="panel">{summary}<ul>{links}</ul></section><p class="note">Reports contain experimental, unvalidated analysis for informational purposes only. They are not investment advice. Data may be delayed or revised; see each report for methodology and limitations.</p></main></body></html>"""


def publish_report(
    site_dir: Path = Path("site"), *, now: datetime | None = None, scheduled: bool = False
) -> Path:
    session = completed_report_session(
        now if now is not None else datetime.now(timezone.utc), latest_completed=scheduled
    )
    report_date = session.date().isoformat()
    report_dir = site_dir / "reports"
    report_path = report_dir / f"{report_date}.html"
    if scheduled and report_path.is_file():
        raise ReportNotReady(f"The {report_date} report is already published")
    forecast_result, indicators = run_daily_update_with_indicators(session)
    report_dir.mkdir(parents=True, exist_ok=True)
    history_path = site_dir / "daily_stats.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    snapshot = _daily_snapshot(report_date, indicators.iloc[-1], forecast_result)
    history = [item for item in history if item.get("date") != report_date]
    history.append(snapshot)
    history = sorted(history, key=lambda item: item["date"])[-7:]
    history_path.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_path.write_text(
        render_daily_report(report_date, forecast_result, indicators.iloc[-1], forecast_result["source"], indicators, history),
        encoding="utf-8",
    )
    index_path = site_dir / "index.html"
    index_path.write_text(render_index(list(report_dir.glob("????-??-??.html"))), encoding="utf-8")
    return report_path


def main() -> None:
    try:
        report_path = publish_report(scheduled=os.environ.get("GITHUB_EVENT_NAME") == "schedule")
    except ReportNotReady as error:
        print(f"Skipping report: {error}. The published archive is unchanged.")
        report_path = None
    else:
        print(report_path)

    if output_path := os.environ.get("GITHUB_OUTPUT"):
        generated = "true" if report_path is not None else "false"
        with Path(output_path).open("a", encoding="utf-8") as output:
            output.write(f"generated={generated}\n")


if __name__ == "__main__":
    main()
