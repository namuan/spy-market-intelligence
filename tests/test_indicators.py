import numpy as np
import pandas as pd
from pathlib import Path

from src.daily_report import _breadth_summary, _changes_section, _daily_snapshot, _history_table, _market_conditions_cards, _outlook_conditions, _trend_assessment, render_daily_report, render_index
from src.forecast import composite_score, forecast, score_breakdown
from src.indicators import calculate_indicators, forward_outcomes
from src.storage import load_market_data, save_forecast, save_market_data


def sample_data(size=400):
    dates = pd.bdate_range("2020-01-01", periods=size)
    price = pd.Series(np.linspace(100, 150, size), index=dates)
    close = pd.DataFrame(
        {
            "SPY": price,
            "^VIX": 20.0,
            "LQD": price * 0.8,
            "IEF": price * 0.7,
            "RSP": price * 0.99,
            "^TNX": 40.0,
            "^IRX": 20.0,
        },
        index=dates,
    )
    ohlc = pd.DataFrame({"High": price * 1.01, "Low": price * 0.99, "Volume": np.arange(size, dtype=np.int64)}, index=dates)
    return close, ohlc


def test_indicators_and_forward_returns():
    close, ohlc = sample_data()
    result = calculate_indicators(close, ohlc)
    outcomes = forward_outcomes(result, horizon=20)
    assert result["sma_20"].notna().sum() > 0
    assert result["rsi_14"].dropna().between(0, 100).all()
    assert np.isclose(result["curve_10y_3m_pct"].iloc[-1], 2.0)
    assert np.isclose(result["curve_10y_3m_change_20d"].iloc[-1], 0.0)
    assert np.isclose(outcomes["forward_return"].iloc[0], close["SPY"].iloc[20] / close["SPY"].iloc[0] - 1)
    assert outcomes["forward_return"].iloc[-1] != outcomes["forward_return"].iloc[-1]


def test_sector_rotation_placeholder_is_excluded_from_composite():
    close, ohlc = sample_data(300)
    indicators = calculate_indicators(close, ohlc)
    breakdown = score_breakdown(indicators.iloc[-1])
    sector = next(item for item in breakdown if item["Category"] == "Sector rotation")
    included = [item for item in breakdown if item["Category"] != "Sector rotation"]

    assert sector["Category score"] is None
    assert sector["Weight"] == 0.0
    assert sector["Composite contribution"] == 0.0
    assert "Not implemented; excluded from composite" in sector["Input"]
    assert np.isclose(sum(item["Weight"] for item in included), 1.0)
    assert "excluded from the composite score" in sector["Scoring rule"]


def test_forecast_with_unimplemented_category_persists_as_strict_json(tmp_path):
    close, ohlc = sample_data(700)
    result = forecast(calculate_indicators(close, ohlc))

    save_forecast("2021-11-02", 150.0, result, tmp_path / "forecast.sqlite3")


def test_composite_score_is_bounded_and_weighted():
    scores = {"Price and momentum": 100, "Breadth proxy": 100, "Credit conditions": 0, "Volatility": 0, "Treasury curve": 0, "Sector rotation": 0}
    assert np.isclose(composite_score(scores), 50)


def test_report_contains_decision_breakdown_and_escapes_provider_text():
    close, ohlc = sample_data(700)
    indicators = calculate_indicators(close, ohlc)
    result = forecast(indicators)
    report = render_daily_report("2021-11-02", result, indicators.iloc[-1], "Source <provider>", indicators)
    assert "Decision breakdown" in report
    assert "Trend direction and strength" in report
    assert "Bullish · strengthening" in report
    assert "What would change the outlook" in report
    assert "BUY BIAS at a composite score of +35 or higher" in report
    assert "Largest current score contributions" in report
    assert "not independent triggers" in report
    assert "Market breadth and rally participation" in report
    assert "Equal-weight RSP and cap-weighted SPY were in line" in report
    assert "True constituent-level market breadth is unavailable" in report
    assert "<th>Contribution</th>" in report
    assert "<th>Scoring rule</th>" in report
    assert "Sector rotation is not implemented and is excluded from the composite score" in report
    assert "Not implemented; excluded from composite" in report
    assert report.count('class="score-chart-card"') == 6
    assert '"rangeslider"' in report
    assert '"rangeselector"' in report
    assert '"scrollZoom"' in report
    assert report.count('"autorange":true') == 5
    assert '"type":"candlestick"' in report
    assert "weekly OHLC candles of available daily category scores" in report
    assert "Price and momentum" in report
    assert "Source &lt;provider&gt;" in report
    assert "descriptive historical rates, not calibrated probabilities" in report


def test_report_renders_missing_optional_sources_and_responsive_layout():
    close, ohlc = sample_data(700)
    close = close.drop(columns=["^VIX", "LQD", "IEF", "RSP", "^TNX", "^IRX"])
    indicators = calculate_indicators(close, ohlc)
    result = forecast(indicators)
    report = render_daily_report("2021-11-02", result, indicators.iloc[-1], "Test source", indicators)

    assert "20-session RSP/SPY relative return unavailable" in report
    assert "Spot VIX unavailable" in report
    assert "10y–3m curve unavailable" in report
    assert "No valid score history is available for this category." in report
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in report
    assert "@media (max-width: 600px)" in report
    assert '"responsive": true' in report
    assert "descriptive historical rates, not calibrated probabilities" in report


def test_outlook_conditions_report_threshold_distance_and_largest_contributors():
    breakdown = [
        {"Category": "Momentum", "Input": "20-session return: 2.00%", "Category score": 40.0, "Composite contribution": 12.0, "Scoring rule": "clip(input)", "Weight": 0.3},
        {"Category": "Credit", "Input": "LQD/IEF: -1.00%", "Category score": -20.0, "Composite contribution": -5.0, "Scoring rule": "clip(input)", "Weight": 0.2},
        {"Category": "Sector rotation", "Input": "Not implemented", "Category score": None, "Composite contribution": 0.0, "Scoring rule": "Not implemented", "Weight": 0.0},
    ]
    hold = _outlook_conditions({"status": "available", "score": 10.0, "score_breakdown": breakdown})
    buy = _outlook_conditions({"status": "available", "score": 35.0, "score_breakdown": breakdown})
    reduce = _outlook_conditions({"status": "available", "score": -35.0, "score_breakdown": breakdown})
    insufficient = _outlook_conditions({"status": "insufficient_evidence"})

    assert "needs to rise 25.0 points" in hold
    assert "fall 45.0 points" in hold
    assert "Momentum" in hold and "Credit" in hold
    assert "Sector rotation" not in hold
    assert "Current score: 35.0 (BUY BIAS)" in buy
    assert "Current score: -35.0 (REDUCE RISK)" in reduce
    assert "distance to a decision threshold cannot be calculated" in insufficient
    assert "no independent indicator triggers" in insufficient


def test_trend_assessment_uses_documented_moving_average_relationships():
    bullish = pd.Series({"spy_close": 110, "sma_20": 108, "sma_50": 105, "sma_200": 100})
    bearish = pd.Series({"spy_close": 90, "sma_20": 92, "sma_50": 95, "sma_200": 100})
    mixed = pd.Series({"spy_close": 110, "sma_20": 108, "sma_50": 105, "sma_200": 115})
    unavailable = pd.Series({"spy_close": 110, "sma_20": 108, "sma_50": 105})

    assert _trend_assessment(bullish)[0] == "Bullish · strengthening"
    assert _trend_assessment(bearish)[0] == "Bearish · weakening"
    assert _trend_assessment(mixed)[0] == "Mixed · strengthening"
    unavailable_label, unavailable_detail = _trend_assessment(unavailable)
    assert unavailable_label == "Direction unavailable · strengthening"
    assert "Requires SPY close, SMA50, and SMA200" in unavailable_detail


def test_breadth_summary_labels_relative_strength_proxy_and_missing_coverage():
    broadening = _breadth_summary(pd.Series({"rsp_spy_return_20d": 0.02}))
    narrowing = _breadth_summary(pd.Series({"rsp_spy_return_20d": -0.015}))
    unavailable = _breadth_summary(pd.Series(dtype=float))

    assert "Proxy suggests broader participation" in broadening
    assert "20-session RSP/SPY relative return: 2.00%" in broadening
    assert "not a constituent-level breadth measure" in broadening
    assert "Proxy suggests narrower, cap-weighted leadership" in narrowing
    assert "True constituent-level market breadth is unavailable" in unavailable
    assert "advance/decline statistics" in unavailable


def test_market_condition_summaries_explain_proxy_inputs_and_missing_data():
    latest = pd.Series(
        {
            "credit_ratio": 1.14,
            "credit_return_20d": -0.02,
            "vix": 24.5,
            "vix_change_5d": 0.1,
            "vix_percentile_5y": 0.8,
            "treasury_10y_pct": 4.2,
            "treasury_3m_pct": 4.5,
            "curve_10y_3m_pct": -0.3,
            "curve_10y_3m_change_20d": 0.15,
        }
    )
    cards = _market_conditions_cards(latest)
    assert "LQD underperformed IEF" in cards
    assert "not a directly observed credit spread" in cards
    assert "Spot VIX is 24.50 and rising" in cards
    assert "not a futures term structure" in cards
    assert "inverted at -0.30 percentage points" in cards
    assert "widened by 0.15 percentage points" in cards
    assert "10-year yield: 4.20%" in cards

    unavailable = _market_conditions_cards(pd.Series(dtype=float))
    assert "20-session LQD/IEF relative-price change unavailable" in unavailable
    assert "Spot VIX unavailable" in unavailable
    assert "10y–3m curve unavailable" in unavailable


def test_daily_snapshot_persists_inputs_for_change_comparisons():
    latest = pd.Series(
        {
            "spy_close": 500.0,
            "rsp_spy_return_20d": 0.01,
            "credit_return_20d": -0.02,
            "vix": 22.0,
            "curve_10y_3m_pct": -0.1,
        }
    )
    snapshot = _daily_snapshot("2026-11-03", latest, {"score": 12.0, "regime": "Neutral", "decision": "HOLD"})
    assert snapshot["spy_close"] == 500.0
    assert snapshot["breadth_proxy_return_20d"] == 0.01
    assert snapshot["credit_return_20d"] == -0.02
    assert snapshot["vix"] == 22.0
    assert snapshot["curve_10y_3m_pct"] == -0.1


def test_changes_section_reports_previous_session_and_significant_deltas():
    sessions = pd.bdate_range("2026-11-02", periods=3)
    previous = {
        "date": sessions[-2].strftime("%Y-%m-%d"), "spy_close": 500.0, "regime": "Neutral",
        "decision": "HOLD", "score": 10.0, "breadth_proxy_return_20d": 0.0,
        "credit_return_20d": 0.0, "vix": 20.0, "curve_10y_3m_pct": 0.0,
    }
    current = {
        "date": sessions[-1].strftime("%Y-%m-%d"), "spy_close": 505.0, "regime": "Bullish",
        "decision": "BUY BIAS", "score": 12.0, "breadth_proxy_return_20d": 0.01,
        "credit_return_20d": -0.01, "vix": 22.0, "curve_10y_3m_pct": -0.2,
    }
    section = _changes_section(current["date"], [previous, current], sessions)
    assert "previous market session" in section
    assert "Composite score" in section
    assert "BUY BIAS" in section
    assert "SPY close" in section
    assert "Breadth proxy" in section
    assert "Credit proxy" in section
    assert "Spot VIX" in section
    assert "10y–3m curve" in section


def test_changes_section_reports_when_conditions_are_unchanged():
    sessions = pd.bdate_range("2026-11-02", periods=2)
    snapshot = {
        "date": sessions[-1].strftime("%Y-%m-%d"), "spy_close": 500.0, "regime": "Neutral",
        "decision": "HOLD", "score": 10.0, "breadth_proxy_return_20d": 0.0,
        "credit_return_20d": 0.0, "vix": 20.0, "curve_10y_3m_pct": 0.0,
    }
    previous = {**snapshot, "date": sessions[0].strftime("%Y-%m-%d")}
    section = _changes_section(snapshot["date"], [previous, snapshot], sessions)
    assert "No defined meaningful-change thresholds were crossed" in section


def test_changes_section_identifies_gaps_and_stale_history():
    sessions = pd.bdate_range("2026-11-02", periods=8)
    previous = {"date": sessions[0].strftime("%Y-%m-%d"), "spy_close": 500.0}
    current = {"date": sessions[2].strftime("%Y-%m-%d"), "spy_close": 501.0}
    skipped = _changes_section(current["date"], [previous, current], sessions[:3])
    assert "2 market sessions elapsed" in skipped
    current["date"] = sessions[-1].strftime("%Y-%m-%d")
    stale = _changes_section(current["date"], [previous, current], sessions)
    assert "comparison omitted as stale" in stale
    first_run = _changes_section(current["date"], [current], sessions)
    assert "No earlier report snapshot" in first_run


def test_history_table_shows_latest_seven_sessions():
    history = [
        {"date": f"2026-11-{day:02d}", "spy_close": 700 + day, "score": float(day)}
        for day in range(1, 10)
    ]
    table = _history_table(history)
    assert table.count("<tr>") == 8
    assert "2026-11-09" in table
    assert "2026-11-03" in table
    assert "2026-11-02" not in table
    assert "$709.00" in table


def test_report_index_links_archived_reports():
    index = render_index([Path("reports/2026-10-30.html"), Path("reports/2026-10-29.html")])
    assert 'href="reports/2026-10-30.html"' in index
    assert "Latest" in index


def test_market_data_storage_serializes_numeric_values(tmp_path):
    close, ohlc = sample_data(3)
    save_market_data(close, {"source": "test"}, ohlc, tmp_path / "test.sqlite3")
    loaded, metadata = load_market_data(tmp_path / "test.sqlite3")
    assert len(loaded) == 3
    assert "SPY_Volume" in loaded
    assert metadata["source"] == "test"


def test_forecast_is_available_after_sufficient_history():
    close, ohlc = sample_data(700)
    result = calculate_indicators(close, ohlc)
    prediction = forecast(result)
    assert prediction["status"] == "available"
    assert 0 <= prediction["positive_probability"] <= 1
    assert prediction["observations"] >= 60
    assert np.isclose(sum(item["Composite contribution"] for item in prediction["score_breakdown"]), prediction["score"])
    assert prediction["decision"] in {"BUY BIAS", "HOLD", "REDUCE RISK"}
    assert "weighted heuristic composite score" in prediction["decision_inputs"]
    if prediction["score"] >= 35:
        assert prediction["decision"] == "BUY BIAS"
        assert "+35" in prediction["decision_reason"]
    elif prediction["score"] <= -35:
        assert prediction["decision"] == "REDUCE RISK"
        assert "-35" in prediction["decision_reason"]
    else:
        assert prediction["decision"] == "HOLD"
        assert "+35 BUY BIAS" in prediction["decision_reason"]
        assert "-35 REDUCE RISK" in prediction["decision_reason"]
    assert len(score_breakdown(result.iloc[-1])) == 6
