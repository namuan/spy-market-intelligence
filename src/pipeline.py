from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.data import MarketDataUnavailable, fetch_market_data
from src.forecast import forecast, walk_forward_brier
from src.indicators import calculate_indicators
from src.market_session import ReportNotReady, report_market_data
from src.storage import connect, save_forecast, save_market_data


def run_daily_update() -> dict:
    result, _ = run_daily_update_with_indicators()
    return result


def run_daily_update_with_indicators(session: pd.Timestamp | None = None) -> tuple[dict, pd.DataFrame]:
    started = datetime.now(timezone.utc).isoformat()
    try:
        try:
            close, ohlc, metadata = fetch_market_data()
        except MarketDataUnavailable as error:
            if session is None:
                raise
            raise ReportNotReady(str(error)) from error
        if session is not None:
            close, ohlc = report_market_data(close, ohlc, session)
            metadata = {**metadata, "latest_observation": session.date().isoformat()}
        save_market_data(close, metadata, ohlc)
        indicators = calculate_indicators(close, ohlc)
        result = forecast(indicators)
        result["backtest"] = walk_forward_brier(indicators)
        result["source"] = metadata["source"]
        result["latest_observation"] = metadata["latest_observation"]
        result["missing_series"] = metadata["missing_series"]
        save_forecast(metadata["latest_observation"], float(indicators["spy_close"].iloc[-1]), result)
        with connect() as connection:
            connection.execute(
                "INSERT INTO pipeline_runs(started_at, status, details) VALUES (?, ?, ?)",
                (started, "success", json.dumps({"latest_observation": metadata["latest_observation"]})),
            )
        return result, indicators
    except ReportNotReady:
        # Expected on a delayed provider feed; nothing has been persisted.
        raise
    except Exception as error:
        with connect() as connection:
            connection.execute(
                "INSERT INTO pipeline_runs(started_at, status, details) VALUES (?, ?, ?)",
                (started, "failed", json.dumps({"error": str(error)})),
            )
        raise


if __name__ == "__main__":
    print(json.dumps(run_daily_update(), indent=2))
